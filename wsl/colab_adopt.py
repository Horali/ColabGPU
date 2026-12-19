"""Adopt an existing healthy Google Colab GPU session (e.g. started in Chrome) into a worker state file.

Uses ``colab_cli.common.State`` / ``StateStore`` to read ``GET /tun/m/assignments`` (0 CU) and
register an unclaimed approved GPU session without calling ``POST /tun/m/assign`` or touching
another worker's active endpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from colab_cli.common import SessionState, State, StateStore, _apply_proxy_info

_APPROVED_ACCELERATORS: frozenset[str] = frozenset({"G4", "A100", "H100"})


def _enum_name(val: Any) -> str:
    if hasattr(val, "value"):
        return str(val.value).upper()
    if hasattr(val, "name"):
        return str(val.name).upper()
    return str(val or "").upper()


def _shape_name(val: Any) -> str:
    if hasattr(val, "name"):
        return str(val.name).upper()
    if hasattr(val, "value"):
        return str(val.value).upper()
    return str(val or "").upper()


def main() -> int:
    ap = argparse.ArgumentParser(description="Adopt an unclaimed Colab GPU session for a worker.")
    ap.add_argument("--config", required=True, help="Worker colab-cli session config JSON path")
    ap.add_argument("--session", required=True, help="Local session alias (e.g. g4_factory_w1)")
    ap.add_argument("--min-vram-gb", type=float, default=0.0)
    ap.add_argument("--peer-config", action="append", default=[], help="Peer worker config paths to exclude")
    ap.add_argument(
        "--require-accelerator",
        default="",
        help="Optional accelerator filter (e.g. G4, H100, A100)",
    )
    ap.add_argument(
        "--prefer-accelerator",
        default="",
        help="Preferred accelerator order leader (e.g. H100 or G4)",
    )
    ap.add_argument(
        "--unregister",
        action="store_true",
        help="Remove --session from local config store without unassigning the remote VM",
    )
    ap.add_argument(
        "--clone-from",
        default="",
        help="Source worker config JSON path to clone an active session from",
    )
    ap.add_argument(
        "--from-session",
        default="",
        help="Source session alias inside --clone-from",
    )
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    store = StateStore(str(cfg_path))

    if args.unregister:
        store.remove(args.session)
        print(json.dumps({"unregistered": True, "session": args.session}))
        return 0

    if str(args.clone_from).strip():
        src_store = StateStore(str(args.clone_from).strip())
        src = src_store.get(str(args.from_session).strip())
        if src is None:
            print(json.dumps({"cloned": False, "reason": "source_session_not_found"}))
            return 1
        cloned = SessionState(
            name=args.session,
            token=src.token,
            url=src.url,
            endpoint=src.endpoint,
            token_expires_at=src.token_expires_at,
            variant=src.variant,
            accelerator=src.accelerator,
            machine_shape=getattr(src, "machine_shape", "STANDARD"),
            kernel_id=None,
            session_id=None,
            last_execution=None,
            running=None,
        )
        store.add(cloned)
        print(json.dumps({"cloned": True, "session": args.session, "endpoint": src.endpoint}))
        return 0

    st = State()
    st.config_path = str(cfg_path)
    assignments = st.client.list_assignments()
    by_endpoint = {a.endpoint: a for a in assignments}

    peer_endpoints: set[str] = set()
    for peer in args.peer_config:
        p = Path(peer)
        if p.is_file():
            for sess in StateStore(str(p)).list().values():
                if getattr(sess, "endpoint", None):
                    peer_endpoints.add(str(sess.endpoint))
    for sess_name, sess in store.list().items():
        if sess_name != args.session and getattr(sess, "endpoint", None):
            peer_endpoints.add(str(sess.endpoint))

    req_acc = str(args.require_accelerator or "").strip().upper()
    existing = store.get(args.session)
    if existing is not None:
        if existing.endpoint in by_endpoint and existing.endpoint not in peer_endpoints:
            live = by_endpoint[existing.endpoint]
            acc_val = _enum_name(live.accelerator)
            shape_val = _shape_name(live.machine_shape)
            if acc_val in _APPROVED_ACCELERATORS and (not req_acc or acc_val == req_acc):
                _apply_proxy_info(existing, live.runtime_proxy_info)
                store.add(existing)
                print(
                    json.dumps(
                        {
                            "adopted": True,
                            "already_owned": True,
                            "endpoint": live.endpoint,
                            "accelerator": acc_val,
                            "machine_shape": shape_val,
                        }
                    )
                )
                return 0
            if not (req_acc and acc_val != req_acc):
                store.remove(args.session)
        else:
            store.remove(args.session)

    min_vram = float(args.min_vram_gb)
    pref_acc = str(args.prefer_accelerator or "").strip().upper()
    if pref_acc == "H100" and min_vram < 75.0:
        priority_map = {"H100": 0, "G4": 1, "A100": 2}
    else:
        priority_map = {"G4": 0, "H100": 1, "A100": 2}

    candidates: list[tuple[int, int, Any, str, str]] = []
    for idx, a in enumerate(assignments):
        if a.endpoint in peer_endpoints:
            continue
        acc_val = _enum_name(a.accelerator)
        shape_val = _shape_name(a.machine_shape)
        if acc_val not in _APPROVED_ACCELERATORS:
            continue
        if req_acc and acc_val != req_acc:
            continue
        if min_vram >= 75.0 and acc_val == "A100" and shape_val != "HIGH_RAM":
            continue
        candidates.append((priority_map.get(acc_val, 99), idx, a, acc_val, shape_val))

    if not candidates:
        print(json.dumps({"adopted": False}))
        return 0

    candidates.sort(key=lambda item: (item[0], item[1]))
    _, _, chosen, acc_val, shape_val = candidates[0]
    info = chosen.runtime_proxy_info
    sess_state = SessionState(
        name=args.session,
        token=info.token,
        url=info.url,
        endpoint=chosen.endpoint,
        token_expires_at=info.expires_at() if hasattr(info, "expires_at") else None,
        variant=_enum_name(chosen.variant),
        accelerator=acc_val,
        machine_shape=shape_val,
    )
    store.add(sess_state)
    print(
        json.dumps(
            {
                "adopted": True,
                "already_owned": False,
                "endpoint": chosen.endpoint,
                "accelerator": acc_val,
                "machine_shape": shape_val,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
