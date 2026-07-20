#!/usr/bin/env python3
"""
STEP 10, genera la matrice Origine -> Destinazione con un modello gravitazionale
DOPPIAMENTE VINCOLATO e produce demand_data.json.gz.

Vincoli garantiti dopo l'arrotondamento:
    - la somma dei flussi in uscita da ogni zona coincide con i lavoratori
      residenti assegnati alla zona;
    - la somma dei flussi in entrata in ogni zona coincide con i posti di lavoro
      stimati nella zona;
    - il totale dei pendolari coincide esattamente con il totale dei lavori.

Metodo:
    1. Produzioni P_i: popolazione della zona, scalata al totale dei lavori.
    2. Attrazioni A_j: lavori della zona.
    3. Deterrenza f(t_ij): funzione del tempo di viaggio sul grafo stradale.
    4. Bilanciamento iterativo IPF/Furness della matrice con entrambi i margini.
    5. Riduzione alle destinazioni principali per origine, con copertura obbligatoria
       di ogni destinazione che possiede lavori, seguita da un nuovo bilanciamento.
    6. Arrotondamento intero tramite un problema di flusso binario, mantenendo
       esattamente i margini di riga e colonna.

Input:
    data-processed/demand/zones_demand.parquet
    data-processed/road-graph/road_nodes.parquet
    data-processed/road-graph/road_edges.parquet
    config/city-model.json

Output:
    data-export/SOF/demand_data.json (+ .json.gz)
    data-processed/demand/od_metadata.json
    data-processed/demand/od_validation.json

Esecuzione:
    python scripts/10_build_od_matrix.py
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra, maximum_flow

LOGGER = logging.getLogger("step10")


def file_sha256(path: Path) -> str:
    """Calcola una firma stabile per invalidare cache costruite su dati diversi."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    g = data.get("gravity", {})
    z = data.get("zones", {})
    return {
        "beta_per_min": float(g.get("beta_per_min", 0.08)),
        "deterrence": str(g.get("deterrence", "exponential")),
        "intrazonal_time_s": float(g.get("intrazonal_time_s", 300)),
        "intrazonal_dist_m": float(g.get("intrazonal_dist_m", 500)),
        "max_dest": int(g.get("max_destinations_per_origin", 40)),
        "destination_expansion_step": int(g.get("destination_expansion_step", 10)),
        "min_flow": int(g.get("min_flow", 1)),
        "ipf_tolerance": float(g.get("ipf_tolerance", 1e-8)),
        "ipf_max_iterations": int(g.get("ipf_max_iterations", 20000)),
        "dp_prefix": str(g.get("point_id_prefix", "sof_dp_")),
        "pop_prefix": str(g.get("pop_id_prefix", "sof_pop_")),
        "connector_speed_kmh": float(z.get("connector_speed_kmh", 20)),
        "directed_fallback_penalty": float(g.get("directed_fallback_penalty", 1.15)),
    }


def largest_remainder(weights: np.ndarray, total: int) -> np.ndarray:
    """Ripartisce un totale intero proporzionalmente, conservando la somma."""
    weights = np.asarray(weights, dtype=float)
    if total <= 0 or len(weights) == 0 or weights.sum() <= 0:
        return np.zeros(len(weights), dtype=np.int64)
    exact = weights / weights.sum() * total
    base = np.floor(exact).astype(np.int64)
    rem = int(total - base.sum())
    if rem > 0:
        base[np.argsort(-(exact - base), kind="stable")[:rem]] += 1
    return base


def _csr_min_graph(
    u: np.ndarray,
    v: np.ndarray,
    weights: np.ndarray,
    n_nodes: int,
) -> csr_matrix:
    """Costruisce una CSR mantenendo il peso minimo fra archi paralleli."""
    order = np.lexsort((v, u))
    su = u[order]
    sv = v[order]
    sw = weights[order]
    starts = np.r_[0, np.flatnonzero((su[1:] != su[:-1]) | (sv[1:] != sv[:-1])) + 1]
    min_w = np.minimum.reduceat(sw, starts)
    min_u = su[starts]
    min_v = sv[starts]
    return csr_matrix((min_w, (min_u, min_v)), shape=(n_nodes, n_nodes))


def build_skims(
    edges: pd.DataFrame,
    n_nodes: int,
    sources: np.ndarray,
    fallback_penalty: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Skim stradali con ripiego non orientato per coppie irraggiungibili.

    Il grafo orientato resta la fonte principale. Soltanto quando una coppia non
    ha alcun percorso orientato viene usato il percorso non orientato, con una
    penalizzazione sul tempo configurabile. Questo evita di perdere intere zone
    a causa di connettori agganciati a segmenti a senso unico problematici.
    """
    u = edges["u"].to_numpy(dtype=np.int64)
    v = edges["v"].to_numpy(dtype=np.int64)
    t = edges["time_s"].to_numpy(dtype=float)
    length = edges["length_m"].to_numpy(dtype=float)
    oneway = edges["oneway"].to_numpy(dtype=bool)

    # Grafo orientato: u -> v sempre, v -> u quando non a senso unico.
    ru = np.concatenate([u, v[~oneway]])
    rv = np.concatenate([v, u[~oneway]])
    rt = np.concatenate([t, t[~oneway]])
    rl = np.concatenate([length, length[~oneway]])
    csr_t = _csr_min_graph(ru, rv, rt, n_nodes)
    csr_l = _csr_min_graph(ru, rv, rl, n_nodes)

    # Grafo di ripiego: ogni arco è percorribile in entrambe le direzioni.
    uu = np.concatenate([u, v])
    uv = np.concatenate([v, u])
    ut = np.concatenate([t, t])
    ul = np.concatenate([length, length])
    csr_t_undirected = _csr_min_graph(uu, uv, ut, n_nodes)
    csr_l_undirected = _csr_min_graph(uu, uv, ul, n_nodes)

    time_skim = np.empty((len(sources), len(sources)), dtype=float)
    dist_skim = np.empty((len(sources), len(sources)), dtype=float)
    fallback_pairs = 0
    chunk = 200
    for start in range(0, len(sources), chunk):
        idx = sources[start:start + chunk]
        dt = dijkstra(csr_t, directed=True, indices=idx)[:, sources]
        dl = dijkstra(csr_l, directed=True, indices=idx)[:, sources]
        missing = ~np.isfinite(dt)
        if missing.any():
            ft = dijkstra(csr_t_undirected, directed=True, indices=idx)[:, sources]
            fl = dijkstra(csr_l_undirected, directed=True, indices=idx)[:, sources]
            usable = missing & np.isfinite(ft)
            dt[usable] = ft[usable] * fallback_penalty
            dl[usable] = fl[usable]
            fallback_pairs += int(usable.sum())
        time_skim[start:start + chunk] = dt
        dist_skim[start:start + chunk] = dl
        LOGGER.info("Skim: %d/%d sorgenti.", min(start + chunk, len(sources)), len(sources))

    remaining_unreachable = int((~np.isfinite(time_skim)).sum())
    return time_skim, dist_skim, {
        "fallback_pairs": fallback_pairs,
        "remaining_unreachable_pairs": remaining_unreachable,
        "fallback_time_penalty": fallback_penalty,
    }


def build_deterrence(total_time_s: np.ndarray, mode: str, beta: float) -> np.ndarray:
    """Costruisce la matrice di deterrenza, azzerando le coppie non raggiungibili."""
    minutes = total_time_s / 60.0
    with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
        if mode == "power":
            kernel = np.where(minutes > 0, minutes ** (-beta), 0.0)
        else:
            kernel = np.exp(-beta * minutes)
    kernel[~np.isfinite(total_time_s)] = 0.0
    kernel[~np.isfinite(kernel)] = 0.0
    kernel[kernel < 0] = 0.0

    # La normalizzazione per riga non cambia la soluzione doppiamente vincolata,
    # ma riduce il rischio di underflow per tempi molto elevati.
    row_max = kernel.max(axis=1, keepdims=True)
    kernel = np.divide(kernel, row_max, out=np.zeros_like(kernel), where=row_max > 0)
    return kernel


def ipf_balance(
    kernel: np.ndarray,
    row_targets: np.ndarray,
    col_targets: np.ndarray,
    tolerance: float,
    max_iterations: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Bilancia una matrice non negativa sui margini con IPF/Furness stabile."""
    row_targets = np.asarray(row_targets, dtype=float)
    col_targets = np.asarray(col_targets, dtype=float)
    if not np.isclose(row_targets.sum(), col_targets.sum(), atol=1e-6):
        raise ValueError(
            f"Margini incompatibili: righe={row_targets.sum()} colonne={col_targets.sum()}"
        )

    flow = np.asarray(kernel, dtype=float).copy()
    active_rows = row_targets > 0
    active_cols = col_targets > 0
    flow[~active_rows, :] = 0.0
    flow[:, ~active_cols] = 0.0

    bad_rows = active_rows & (flow.sum(axis=1) <= 0)
    bad_cols = active_cols & (flow.sum(axis=0) <= 0)
    if bad_rows.any() or bad_cols.any():
        raise ValueError(
            "Supporto OD non fattibile: "
            f"{int(bad_rows.sum())} origini e {int(bad_cols.sum())} destinazioni isolate."
        )

    total = float(row_targets.sum())
    flow *= total / flow.sum()
    converged = False
    max_row_rel = float("inf")
    max_col_rel = float("inf")
    iteration = 0

    for iteration in range(1, max_iterations + 1):
        row_sums = flow.sum(axis=1)
        if np.any(active_rows & (row_sums <= 0)):
            break
        row_scale = np.divide(
            row_targets, row_sums, out=np.zeros_like(row_targets), where=row_sums > 0
        )
        flow *= row_scale[:, None]

        col_sums = flow.sum(axis=0)
        if np.any(active_cols & (col_sums <= 0)):
            break
        col_scale = np.divide(
            col_targets, col_sums, out=np.zeros_like(col_targets), where=col_sums > 0
        )
        flow *= col_scale[None, :]

        if iteration == 1 or iteration % 10 == 0:
            row_sums = flow.sum(axis=1)
            col_sums = flow.sum(axis=0)
            row_den = np.maximum(row_targets, 1.0)
            col_den = np.maximum(col_targets, 1.0)
            max_row_rel = float(np.max(np.abs(row_sums - row_targets) / row_den))
            max_col_rel = float(np.max(np.abs(col_sums - col_targets) / col_den))
            if max(max_row_rel, max_col_rel) <= tolerance:
                converged = True
                break

    row_sums = flow.sum(axis=1)
    col_sums = flow.sum(axis=0)
    row_den = np.maximum(row_targets, 1.0)
    col_den = np.maximum(col_targets, 1.0)
    max_row_rel = float(np.max(np.abs(row_sums - row_targets) / row_den))
    max_col_rel = float(np.max(np.abs(col_sums - col_targets) / col_den))
    converged = converged or max(max_row_rel, max_col_rel) <= tolerance

    return flow, {
        "converged": converged,
        "iterations": iteration,
        "max_row_relative_error": max_row_rel,
        "max_col_relative_error": max_col_rel,
    }


def support_is_feasible(
    mask: np.ndarray, row_targets: np.ndarray, col_targets: np.ndarray
) -> bool:
    """Verifica con un flusso massimo se il supporto può rispettare i margini."""
    n_rows, n_cols = mask.shape
    source = 0
    row_offset = 1
    col_offset = row_offset + n_rows
    sink = col_offset + n_cols
    total_nodes = sink + 1

    rr, cc = np.nonzero(mask)
    active_r = np.flatnonzero(row_targets > 0)
    active_c = np.flatnonzero(col_targets > 0)
    total = int(np.sum(row_targets))

    graph_r = np.concatenate([
        np.full(len(active_r), source, dtype=np.int64),
        row_offset + rr,
        col_offset + active_c,
    ])
    graph_c = np.concatenate([
        row_offset + active_r,
        col_offset + cc,
        np.full(len(active_c), sink, dtype=np.int64),
    ])
    graph_cap = np.concatenate([
        np.asarray(row_targets[active_r], dtype=np.int64),
        np.full(len(rr), total, dtype=np.int64),
        np.asarray(col_targets[active_c], dtype=np.int64),
    ])
    graph = coo_matrix(
        (graph_cap, (graph_r, graph_c)), shape=(total_nodes, total_nodes), dtype=np.int64
    ).tocsr()
    result = maximum_flow(graph, source, sink, method="dinic")
    return int(result.flow_value) == total


def destination_mask(
    balanced_flow: np.ndarray,
    row_targets: np.ndarray,
    col_targets: np.ndarray,
    max_destinations: int,
) -> np.ndarray:
    """Crea un supporto ridotto con copertura di capacità delle destinazioni.

    Una parte degli slot di ogni origine viene riservata alla copertura globale.
    Per ciascuna destinazione, le produzioni delle origini collegate devono essere
    sufficienti ad assorbire tutti i lavori della colonna. Questo evita maschere
    apparentemente complete ma impossibili da bilanciare.
    """
    n_rows, n_cols = balanced_flow.shape
    active_rows = np.flatnonzero(row_targets > 0)
    active_cols = np.flatnonzero(col_targets > 0)
    k = max(1, min(max_destinations, len(active_cols)))
    reserve_slots = 1 if k > 1 else 0
    base_k = max(1, k - reserve_slots)
    mask = np.zeros((n_rows, n_cols), dtype=bool)

    # Prima selezione locale, lasciando almeno uno slot per le correzioni globali.
    for i in active_rows:
        values = balanced_flow[i, active_cols]
        candidates = active_cols[values > 0]
        if len(candidates) <= base_k:
            mask[i, candidates] = True
        else:
            local = np.argpartition(-balanced_flow[i, candidates], base_k - 1)[:base_k]
            mask[i, candidates[local]] = True

    degrees = mask.sum(axis=1).astype(np.int64)

    # Colonne più difficili per prime: grandi lavori rispetto alla capacità già
    # collegata. In ogni colonna si aggiungono origini fino a coprire A_j.
    current_capacity = np.array([
        int(row_targets[mask[:, j]].sum()) for j in range(n_cols)
    ], dtype=np.int64)
    difficulty = np.divide(
        col_targets,
        np.maximum(current_capacity, 1),
        out=np.zeros_like(col_targets, dtype=float),
        where=col_targets > 0,
    )
    col_order = active_cols[np.argsort(-difficulty[active_cols], kind="stable")]

    for j in col_order:
        needed = int(col_targets[j] - row_targets[mask[:, j]].sum())
        if needed <= 0 and mask[:, j].any():
            continue

        candidates = active_rows[(~mask[active_rows, j]) & (balanced_flow[active_rows, j] > 0)]
        if len(candidates) == 0:
            raise ValueError(f"La destinazione {j} non è raggiungibile da nessuna origine.")

        # Prima usa gli slot ancora disponibili, poi consente un superamento solo
        # se strettamente necessario per rendere il supporto fattibile.
        free = candidates[degrees[candidates] < k]
        overflow = candidates[degrees[candidates] >= k]
        ordered_parts = []
        for part in (free, overflow):
            if len(part):
                # Privilegia il flusso teorico e, a parità, la produzione capiente.
                score = balanced_flow[part, j] * np.sqrt(np.maximum(row_targets[part], 1))
                ordered_parts.append(part[np.argsort(-score, kind="stable")])
        ordered = np.concatenate(ordered_parts) if ordered_parts else candidates

        for i in ordered:
            mask[i, j] = True
            degrees[i] += 1
            needed -= int(row_targets[i])
            if needed <= 0:
                break

        if needed > 0:
            raise ValueError(
                f"Capacità insufficiente per la destinazione {j}: mancano {needed} unità."
            )

    return mask


def sparsify_and_rebalance(
    kernel: np.ndarray,
    full_flow: np.ndarray,
    row_targets: np.ndarray,
    col_targets: np.ndarray,
    requested_max_dest: int,
    expansion_step: int,
    tolerance: float,
    max_iterations: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Riduce il supporto e ripete IPF, ampliandolo se necessario."""
    active_destinations = int((col_targets > 0).sum())
    if active_destinations == 0:
        return full_flow, kernel > 0, {
            "requested_max_destinations": requested_max_dest,
            "used_max_destinations": 0,
            "attempts": 0,
            "ipf": {"converged": True, "iterations": 0},
        }

    start_k = max(1, min(requested_max_dest, active_destinations))
    step = max(1, expansion_step)
    attempts = 0
    last_stats: dict[str, Any] = {}

    for k in list(range(start_k, active_destinations + 1, step)) + [active_destinations]:
        attempts += 1
        mask = destination_mask(full_flow, row_targets, col_targets, k)
        if not support_is_feasible(mask, row_targets, col_targets):
            last_stats = {
                "converged": False,
                "error": "supporto non fattibile secondo il flusso massimo",
            }
            continue
        sparse_kernel = np.where(mask, kernel, 0.0)
        try:
            flow, stats = ipf_balance(
                sparse_kernel,
                row_targets,
                col_targets,
                tolerance=tolerance,
                max_iterations=max_iterations,
            )
        except ValueError as exc:
            last_stats = {"converged": False, "error": str(exc)}
            continue
        last_stats = stats
        if stats["converged"]:
            per_row = mask.sum(axis=1)
            return flow, mask, {
                "requested_max_destinations": requested_max_dest,
                "used_max_destinations": k,
                "actual_max_supported_destinations": int(per_row.max(initial=0)),
                "mean_supported_destinations": float(per_row[row_targets > 0].mean()),
                "support_pairs": int(mask.sum()),
                "attempts": attempts,
                "ipf": stats,
            }

    raise RuntimeError(
        "Impossibile bilanciare la matrice dopo l'espansione del supporto. "
        f"Ultimo risultato: {last_stats}"
    )


def integerize_transport(
    flow: np.ndarray,
    row_targets: np.ndarray,
    col_targets: np.ndarray,
    support_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Arrotonda la matrice mantenendo esattamente entrambi i margini.

    Dopo il pavimento delle celle, le unità residue vengono assegnate tramite un
    flusso massimo bipartito con capacità unitaria sulle coppie OD ammesse.
    """
    row_targets = np.asarray(row_targets, dtype=np.int64)
    col_targets = np.asarray(col_targets, dtype=np.int64)
    base = np.floor(flow + 1e-10).astype(np.int64)
    base[~support_mask] = 0

    row_residual = row_targets - base.sum(axis=1)
    col_residual = col_targets - base.sum(axis=0)
    if np.any(row_residual < 0) or np.any(col_residual < 0):
        raise RuntimeError("Errore numerico: il pavimento supera uno dei margini.")
    if int(row_residual.sum()) != int(col_residual.sum()):
        raise RuntimeError("Residui incompatibili durante l'arrotondamento.")

    residual_total = int(row_residual.sum())
    if residual_total == 0:
        return base, {"residual_units": 0, "flow_status": "not_needed"}

    n_rows, n_cols = flow.shape
    source = 0
    row_offset = 1
    col_offset = row_offset + n_rows
    sink = col_offset + n_cols
    total_nodes = sink + 1

    # Le celle con parte frazionaria più alta vengono inserite per prime. Il
    # massimo flusso non ottimizza un costo, ma questo ordine rende il risultato
    # deterministico e tende a favorire gli arrotondamenti naturali.
    rr, cc = np.nonzero(support_mask)
    fractions = flow[rr, cc] - np.floor(flow[rr, cc] + 1e-10)
    order = np.lexsort((cc, rr, -fractions))
    rr = rr[order]
    cc = cc[order]

    active_r = np.flatnonzero(row_residual > 0)
    active_c = np.flatnonzero(col_residual > 0)
    graph_r = np.concatenate([
        np.full(len(active_r), source, dtype=np.int64),
        row_offset + rr,
        col_offset + active_c,
    ])
    graph_c = np.concatenate([
        row_offset + active_r,
        col_offset + cc,
        np.full(len(active_c), sink, dtype=np.int64),
    ])
    graph_cap = np.concatenate([
        row_residual[active_r],
        np.ones(len(rr), dtype=np.int64),
        col_residual[active_c],
    ]).astype(np.int64)
    graph = coo_matrix(
        (graph_cap, (graph_r, graph_c)), shape=(total_nodes, total_nodes), dtype=np.int64
    ).tocsr()
    result = maximum_flow(graph, source, sink, method="dinic")
    if int(result.flow_value) != residual_total:
        raise RuntimeError(
            "Arrotondamento intero non riuscito: "
            f"flusso={int(result.flow_value)}, residuo={residual_total}."
        )

    flow_graph = result.flow.tocsr()
    increments = np.asarray(
        flow_graph[row_offset + rr, col_offset + cc]
    ).reshape(-1).astype(np.int64)
    increments = np.maximum(increments, 0)
    integer_flow = base.copy()
    integer_flow[rr, cc] += increments

    if not np.array_equal(integer_flow.sum(axis=1), row_targets):
        raise RuntimeError("L'arrotondamento non conserva i margini di origine.")
    if not np.array_equal(integer_flow.sum(axis=0), col_targets):
        raise RuntimeError("L'arrotondamento non conserva i margini di destinazione.")

    return integer_flow, {
        "residual_units": residual_total,
        "flow_edges": int(len(rr)),
        "flow_status": "maximum_flow_complete",
    }


def weighted_share(values: np.ndarray, weights: np.ndarray, condition: np.ndarray) -> float:
    total = float(weights.sum())
    if total <= 0:
        return 0.0
    return float(weights[condition].sum() / total)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--zones", type=Path, default=Path("data-processed/demand/zones_demand.parquet")
    )
    parser.add_argument(
        "--nodes", type=Path, default=Path("data-processed/road-graph/road_nodes.parquet")
    )
    parser.add_argument(
        "--edges", type=Path, default=Path("data-processed/road-graph/road_edges.parquet")
    )
    parser.add_argument("--config", type=Path, default=Path("config/city-model.json"))
    parser.add_argument(
        "--output", type=Path, default=Path("data-export/SOF/demand_data.json.gz")
    )
    parser.add_argument("--meta-dir", type=Path, default=Path("data-processed/demand"))
    parser.add_argument(
        "--skim-cache", type=Path, default=Path("data-processed/demand/od_skims.npz")
    )
    parser.add_argument("--rebuild-skims", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config)
    if cfg["min_flow"] != 1:
        raise ValueError(
            "gravity.min_flow deve essere 1 per garantire i margini esatti dopo "
            "l'arrotondamento intero."
        )

    started = datetime.now(timezone.utc)
    zones = gpd.read_parquet(args.zones)
    nodes = gpd.read_parquet(args.nodes)
    edges = pd.read_parquet(args.edges, columns=["u", "v", "time_s", "length_m", "oneway"])
    n_nodes = int(nodes["node_id"].max()) + 1
    LOGGER.info("Zone %d, nodi %d, archi %d.", len(zones), n_nodes, len(edges))

    zones = zones[(zones["population"] > 0) | (zones["jobs"] > 0)].reset_index(drop=True)
    LOGGER.info("Zone con domanda (pop>0 o jobs>0): %d.", len(zones))

    sources = zones["connector_node_id"].to_numpy(dtype=np.int64)
    access_m = zones["connector_dist_m"].to_numpy(dtype=float)
    access_s = access_m / (cfg["connector_speed_kmh"] / 3.6)

    edge_signature = file_sha256(args.edges)
    cache_ok = False
    if args.skim_cache.exists() and not args.rebuild_skims:
        try:
            cached = np.load(args.skim_cache, allow_pickle=False)
            cached_sources = cached["sources"]
            cached_penalty = float(cached["fallback_penalty"][0])
            cached_edge_signature = str(cached["edge_signature"][0])
            if (
                np.array_equal(cached_sources, sources)
                and np.isclose(cached_penalty, cfg["directed_fallback_penalty"])
                and cached_edge_signature == edge_signature
            ):
                time_skim = cached["time_skim"]
                dist_skim = cached["dist_skim"]
                skim_stats = {
                    "fallback_pairs": int(cached["fallback_pairs"][0]),
                    "remaining_unreachable_pairs": int(
                        cached["remaining_unreachable_pairs"][0]
                    ),
                    "fallback_time_penalty": cached_penalty,
                    "loaded_from_cache": True,
                }
                cache_ok = True
                LOGGER.info("Skim caricati dalla cache %s.", args.skim_cache)
        except (KeyError, OSError, ValueError):
            cache_ok = False

    if not cache_ok:
        LOGGER.info("Calcolo skim di tempo e distanza (Dijkstra multi-sorgente).")
        time_skim, dist_skim, skim_stats = build_skims(
            edges, n_nodes, sources, cfg["directed_fallback_penalty"]
        )
        skim_stats["loaded_from_cache"] = False
        args.skim_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.skim_cache,
            time_skim=time_skim,
            dist_skim=dist_skim,
            sources=sources,
            fallback_penalty=np.array([cfg["directed_fallback_penalty"]]),
            edge_signature=np.array([edge_signature]),
            fallback_pairs=np.array([skim_stats["fallback_pairs"]]),
            remaining_unreachable_pairs=np.array([
                skim_stats["remaining_unreachable_pairs"]
            ]),
        )

    if skim_stats["fallback_pairs"]:
        LOGGER.warning(
            "Usato fallback non orientato penalizzato per %d coppie OD.",
            skim_stats["fallback_pairs"],
        )
    total_time = time_skim + access_s[:, None] + access_s[None, :]
    total_dist = dist_skim + access_m[:, None] + access_m[None, :]
    np.fill_diagonal(total_time, cfg["intrazonal_time_s"])
    np.fill_diagonal(total_dist, cfg["intrazonal_dist_m"])

    pop = zones["population"].to_numpy(dtype=float)
    jobs_float = zones["jobs"].to_numpy(dtype=float)
    jobs_int = np.rint(jobs_float).astype(np.int64)
    if not np.allclose(jobs_float, jobs_int, atol=1e-6):
        raise ValueError("Il campo jobs contiene valori non interi.")
    total_jobs = int(jobs_int.sum())
    productions_int = largest_remainder(pop, total_jobs)

    LOGGER.info("Costruzione matrice di deterrenza %s.", cfg["deterrence"])
    kernel = build_deterrence(total_time, cfg["deterrence"], cfg["beta_per_min"])

    LOGGER.info("Primo bilanciamento IPF su tutte le coppie raggiungibili.")
    full_flow, full_ipf = ipf_balance(
        kernel,
        productions_int,
        jobs_int,
        tolerance=cfg["ipf_tolerance"],
        max_iterations=cfg["ipf_max_iterations"],
    )
    if not full_ipf["converged"]:
        raise RuntimeError(f"IPF completo non convergente: {full_ipf}")

    LOGGER.info(
        "Riduzione del supporto, obiettivo %d destinazioni per origine, poi nuovo IPF.",
        cfg["max_dest"],
    )
    sparse_flow, support_mask, sparse_stats = sparsify_and_rebalance(
        kernel=kernel,
        full_flow=full_flow,
        row_targets=productions_int,
        col_targets=jobs_int,
        requested_max_dest=cfg["max_dest"],
        expansion_step=cfg["destination_expansion_step"],
        tolerance=cfg["ipf_tolerance"],
        max_iterations=cfg["ipf_max_iterations"],
    )

    LOGGER.info("Arrotondamento intero con conservazione esatta dei margini.")
    integer_flow, rounding_stats = integerize_transport(
        sparse_flow, productions_int, jobs_int, support_mask
    )

    # Identificatori stabili rispetto all'ordine delle zone filtrate.
    dp_prefix, pop_prefix = cfg["dp_prefix"], cfg["pop_prefix"]
    point_ids = [f"{dp_prefix}{i + 1:05d}" for i in range(len(zones))]
    pops: list[dict[str, Any]] = []
    pop_ids_by_point: dict[str, list[str]] = {pid: [] for pid in point_ids}

    nz_i, nz_j = np.nonzero(integer_flow > 0)
    # Ordine deterministico: origine, poi flusso decrescente, poi destinazione.
    order = np.lexsort((nz_j, -integer_flow[nz_i, nz_j], nz_i))
    for idx in order:
        i = int(nz_i[idx])
        j = int(nz_j[idx])
        size = int(integer_flow[i, j])
        pop_id = f"{pop_prefix}{len(pops) + 1:07d}"
        pops.append({
            "id": pop_id,
            "size": size,
            "residenceId": point_ids[i],
            "jobId": point_ids[j],
            "drivingSeconds": int(round(total_time[i, j])),
            "drivingDistance": int(round(total_dist[i, j])),
        })
        pop_ids_by_point[point_ids[i]].append(pop_id)

    points = [{
        "id": point_ids[i],
        "location": [round(float(z.centroid_lon), 7), round(float(z.centroid_lat), 7)],
        "jobs": int(jobs_int[i]),
        "residents": int(round(float(z.population))),
        "popIds": pop_ids_by_point[point_ids[i]],
    } for i, z in enumerate(zones.itertuples())]
    demand = {"points": points, "pops": pops}

    # Validazioni finali sui dati effettivamente esportati.
    row_sums = integer_flow.sum(axis=1)
    col_sums = integer_flow.sum(axis=0)
    row_diff = row_sums - productions_int
    col_diff = col_sums - jobs_int
    assigned = int(integer_flow.sum())
    if assigned != total_jobs or np.any(row_diff != 0) or np.any(col_diff != 0):
        raise RuntimeError("Validazione finale dei margini OD fallita.")

    sizes = integer_flow[nz_i, nz_j].astype(np.int64)
    secs = total_time[nz_i, nz_j]
    dists = total_dist[nz_i, nz_j]
    weighted_seconds = float((secs * sizes).sum())
    mean_commute = weighted_seconds / assigned if assigned else 0.0
    active_job_cols = jobs_int > 0
    used_job_cols = col_sums > 0
    destination_totals = np.sort(col_sums[active_job_cols])[::-1]

    destination_shares = {}
    for k in (10, 20, 40, 50):
        destination_shares[f"top_{k}"] = (
            float(destination_totals[:k].sum() / assigned) if assigned else 0.0
        )

    trip_stats = {
        "intrazonal_share": weighted_share(secs, sizes, nz_i == nz_j),
        "under_15_min_share": weighted_share(secs, sizes, secs <= 15 * 60),
        "under_30_min_share": weighted_share(secs, sizes, secs <= 30 * 60),
        "under_60_min_share": weighted_share(secs, sizes, secs <= 60 * 60),
        "under_90_min_share": weighted_share(secs, sizes, secs <= 90 * 60),
        "mean_commute_seconds": mean_commute,
        "mean_commute_minutes": mean_commute / 60.0,
        "mean_commute_distance_m": float((dists * sizes).sum() / assigned) if assigned else 0.0,
    }

    validation = {
        "status": "passed",
        "checks": {
            "total_departures_equal_total_jobs": assigned == total_jobs,
            "all_origin_margins_exact": bool(np.all(row_diff == 0)),
            "all_destination_margins_exact": bool(np.all(col_diff == 0)),
            "every_job_destination_used": bool(np.all(used_job_cols[active_job_cols])),
            "all_references_reachable": bool(np.all(np.isfinite(total_time[nz_i, nz_j]))),
        },
        "margins": {
            "total_jobs": total_jobs,
            "assigned_commuters": assigned,
            "max_origin_absolute_error": int(np.abs(row_diff).max(initial=0)),
            "max_destination_absolute_error": int(np.abs(col_diff).max(initial=0)),
            "destinations_with_jobs": int(active_job_cols.sum()),
            "destinations_receiving_commuters": int((col_sums > 0).sum()),
        },
        "concentration": destination_shares,
        "trips": {k: round(v, 6) for k, v in trip_stats.items()},
        "skims": skim_stats,
        "support": sparse_stats,
        "rounding": rounding_stats,
    }

    out_gz = args.output
    out_gz.parent.mkdir(parents=True, exist_ok=True)
    out_json = out_gz.with_suffix("") if out_gz.suffix == ".gz" else out_gz
    payload = json.dumps(demand, ensure_ascii=False, separators=(",", ":"))
    out_json.write_text(payload, encoding="utf-8")
    with gzip.open(out_gz, "wt", encoding="utf-8") as fh:
        fh.write(payload)

    finished = datetime.now(timezone.utc)
    metadata = {
        "status": "completed",
        "model": "doubly_constrained_gravity_ipf",
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "duration_seconds": (finished - started).total_seconds(),
        "zones_with_demand": int(len(zones)),
        "points": len(points),
        "pops": len(pops),
        "total_residents": int(sum(p["residents"] for p in points)),
        "total_jobs": total_jobs,
        "assigned_commuters": assigned,
        "mean_commute_seconds": round(mean_commute, 1),
        "mean_commute_minutes": round(mean_commute / 60.0, 1),
        "beta_per_min": cfg["beta_per_min"],
        "deterrence": cfg["deterrence"],
        "skims": skim_stats,
        "full_ipf": full_ipf,
        "sparse_support": sparse_stats,
        "rounding": rounding_stats,
        "outputs": {
            "demand_gz": str(out_gz.resolve()),
            "demand_json": str(out_json.resolve()),
            "validation": str((args.meta_dir / "od_validation.json").resolve()),
        },
    }
    args.meta_dir.mkdir(parents=True, exist_ok=True)
    (args.meta_dir / "od_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.meta_dir / "od_validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    LOGGER.info("=" * 60)
    LOGGER.info("STEP 10 completato: %d punti, %d gruppi pendolari.", len(points), len(pops))
    LOGGER.info(
        "Residenti %d | Lavori %d | Pendolari assegnati %d.",
        metadata["total_residents"], total_jobs, assigned,
    )
    LOGGER.info(
        "Destinazioni con lavori %d | destinazioni utilizzate %d.",
        validation["margins"]["destinations_with_jobs"],
        validation["margins"]["destinations_receiving_commuters"],
    )
    LOGGER.info("Tempo medio di commuting: %.1f min.", metadata["mean_commute_minutes"])
    LOGGER.info("Validazione margini: SUPERATA.")
    LOGGER.info("Output: %s", out_gz)


if __name__ == "__main__":
    main()
