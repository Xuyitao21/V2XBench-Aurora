import argparse
import glob
import json
import os
import re
import pickle
import xml.etree.ElementTree as ET
from collections import defaultdict, Counter
import numpy as np

SCEN_INTERSECTION_TURN = {
    "VehicleTurningRoute", "VehicleTurningRoutePedestrian",
    "SignalizedJunctionLeftTurn", "SignalizedJunctionRightTurn",
    "NonSignalizedJunctionLeftTurn", "NonSignalizedJunctionRightTurn",
    "PriorityAtJunction", "BlockedIntersection", "InvadingTurn",
    "OppositeVehicleTakingPriority", "OppositeVehicleRunningRedLight",
}
SCEN_VRU_CROSSING = {
    "DynamicObjectCrossing", "ParkingCrossingPedestrian",
    "CrossingBicycleFlow", "PedestrianCrossing",
    "VehicleTurningRoutePedestrian",
}
SCEN_CORNER_CASE = {
    "OppositeVehicleRunningRedLight", "Accident", "AccidentTwoWays",
    "StaticCutIn", "ParkingCutIn", "HighwayCutIn",
    "HardBreakRoute", "ControlLoss",
    "ConstructionObstacle", "ConstructionObstacleTwoWays",
    "ParkedObstacle", "ParkedObstacleTwoWays",
    "YieldToEmergencyVehicle", "VehicleOpensDoorTwoWays",
    "HazardAtSideLane", "HazardAtSideLaneTwoWays",
    "MergerIntoSlowTraffic", "MergerIntoSlowTrafficV2",
    "InterurbanActorFlow", "InterurbanAdvancedActorFlow",
    "EnterActorFlow", "HighwayExit",
}


VRU_BIKES = {"vehicle.gazelle.omafiets", "vehicle.diamondback.century",
             "vehicle.bh.crossbike"}
def is_vru(nm):
    return nm.startswith("walker") or nm in VRU_BIKES

TURN_YAWRATE = np.deg2rad(2.0)


CONSTRUCTION_PROPS = {"static.prop.constructioncone", "static.prop.mesh"}
SCEN_CONSTRUCTION = {"ConstructionObstacle", "ConstructionObstacleTwoWays"}

SCEN_STATIC_VEH = {"Accident", "AccidentTwoWays",
                   "ParkedObstacle", "ParkedObstacleTwoWays",
                   "HazardAtSideLane", "HazardAtSideLaneTwoWays",
                   "VehicleOpensDoorTwoWays"}

SCEN_CUTIN = {"StaticCutIn", "ParkingCutIn", "HighwayCutIn"}

SCEN_RAMP = {"HighwayExit", "MergerIntoSlowTraffic", "MergerIntoSlowTrafficV2",
             "InterurbanActorFlow", "InterurbanAdvancedActorFlow",
             "EnterActorFlow"}

SCEN_HARDBRAKE = {"HardBreakRoute"}


VEH_STATIC_SPD = 0.5
NEAR_D_STATIC = 20.0
NEAR_L_STATIC = 6.0
NEAR_D_CUTIN = 25.0
NEAR_L_CUTIN = 8.0
CUTIN_VY_MIN = 0.5
RAMP_YAWRATE = np.deg2rad(1.0)
RAMP_MOVE_MIN = 3.0
HARDBRAKE_DECEL = 1.5


def is_veh(nm):
    return nm.startswith("vehicle") and not (nm in VRU_BIKES)


def hit_front_object(inf_i, cls_pred, d, l, static_only=False,
                     cutin=False):


    gb = np.asarray(inf_i.get("gt_boxes", []), dtype=float)
    names = inf_i.get("gt_names", [])
    if gb.ndim != 2 or len(gb) == 0:
        return False
    for b, nm in zip(gb, names):
        if not cls_pred(nm):
            continue
        x, y = b[0], b[1]
        vx, vy = (b[7], b[8]) if len(b) >= 9 else (0.0, 0.0)
        if not (0.0 <= x <= d and abs(y) <= l):
            continue
        if static_only and np.hypot(vx, vy) > VEH_STATIC_SPD:
            continue
        if cutin:

            if abs(vy) < CUTIN_VY_MIN or (y > 0 and vy >= 0) or (y < 0 and vy <= 0):
                continue
        return True
    return False


def merge_intervals(hit, radius, n):

    segs = []
    i = 0
    while i < len(hit):
        if hit[i]:
            j = i
            while j + 1 < len(hit) and hit[j + 1]:
                j += 1
            segs.append([max(0, i - radius), min(n, j + 1 + radius)])
            i = j + 1
        else:
            i += 1

    if not segs:
        return []
    segs.sort()
    out = [segs[0]]
    for s, e in segs[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def map_scenario(route):
    m = re.match(r"([A-Za-z]+)_", route or "")
    return m.group(1) if m else "UNK"


def route_id_candidates(folder, route, scen):


    keys = []
    m = re.match(r"([A-Za-z]+)_(\d+_\d+)$", route or "")
    if m:
        keys.append(f"{scen}_{m.group(2)}")

    fm = re.match(r"Town\w+?_Rep\d+_(.+?)_route\d+_", folder)
    if fm:
        keys.append(f"{scen}_{fm.group(1)}")
    return keys


def build_xml_index(routes_root):


    idx = {}
    for p in glob.glob(os.path.join(routes_root, "*", "*", "*.xml")):
        scen = os.path.basename(os.path.dirname(p))
        stem = os.path.splitext(os.path.basename(p))[0]
        idx[f"{scen}_{stem}"] = p
    return idx


def parse_triggers(xml_path):

    out = []
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return out
    for tp in root.iter("trigger_point"):
        try:
            out.append((float(tp.get("x")), float(tp.get("y"))))
        except (TypeError, ValueError):
            continue
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default="data/infos/V2Xbench_infos_train.pkl")
    ap.add_argument("--routes", default="data/splits/resampling_routes")
    ap.add_argument("--out", default="data/infos/seq_resample_labels_train.json")

    ap.add_argument("--w-turn", type=int, default=6, help="Frame padding on each side of a turning interval")
    ap.add_argument("--w-corner", type=int, default=30,
                    help="Fallback frames after the scenario trigger")
    ap.add_argument("--w-corner-pre", type=int, default=6,
                    help="Fallback frames before the scenario trigger")
    ap.add_argument("--w-corner-pad", type=int, default=6,
                    help="Frame padding around detected hazard intervals")
    ap.add_argument("--w-vru", type=int, default=6, help="Frame padding around VRU crossing intervals")

    ap.add_argument("--vru-dist", type=float, default=40.0, help="Forward detection range in meters")
    ap.add_argument("--vru-lat", type=float, default=12.0, help="Absolute lateral detection range in meters")
    ap.add_argument("--vru-vmin", type=float, default=0.5, help="Minimum VRU speed in meters per second")
    args = ap.parse_args()

    d = pickle.load(open(args.pkl, "rb"))
    inf = d["infos"] if isinstance(d, dict) and "infos" in d else d
    xml_idx = build_xml_index(args.routes)
    print(f"xml index: {len(xml_idx)} files")

    seq_idx = defaultdict(list)
    for i, x in enumerate(inf):
        seq_idx[x["folder"]].append(i)

    labels = {}
    cat_counter = Counter()
    pain_frame_counter = Counter()
    corner_method_counter = Counter()
    trig_ok = trig_miss_xml = trig_far = 0
    for folder, idxs in seq_idx.items():
        route = inf[idxs[0]].get("route", "")
        scen = map_scenario(route)
        n = len(idxs)

        cats = []
        if scen in SCEN_INTERSECTION_TURN:
            cats.append("intersection_turn")
        if scen in SCEN_VRU_CROSSING:
            cats.append("vru_crossing")
        if scen in SCEN_CORNER_CASE:
            cats.append("corner_case")


        trigger_frame = -1
        trigger_dist = None
        xml_path = None
        for key in route_id_candidates(folder, route, scen):
            if key in xml_idx:
                xml_path = xml_idx[key]; break
        if xml_path is not None:
            trigs = parse_triggers(xml_path)
            if trigs:
                ets = np.array([np.asarray(inf[i]["ego_translation"],
                                dtype=float)[:2] for i in idxs])
                best_d = 1e18
                for (tx, ty) in trigs:
                    t = np.array([tx, -ty])
                    dd = np.linalg.norm(ets - t, axis=1)
                    k = int(np.argmin(dd))
                    if dd[k] < best_d:
                        best_d = dd[k]; trigger_frame = k
                trigger_dist = round(float(best_d), 2)
                if best_d <= 5.0:
                    trig_ok += 1
                else:
                    trig_far += 1
            else:
                trig_miss_xml += 1
        else:
            trig_miss_xml += 1


        pain = {}


        if "intersection_turn" in cats:
            yaws = np.array([float(inf[i].get("ego_yaw", 0.0) or 0.0)
                             for i in idxs])
            adyaw = np.abs(np.arctan2(np.sin(np.diff(yaws)),
                                      np.cos(np.diff(yaws))))
            hit = np.zeros(n, bool)
            hit[1:] = adyaw > TURN_YAWRATE
            segs = merge_intervals(hit, args.w_turn, n)
            if segs:
                pain["intersection_turn"] = segs


        corner_method = None
        if "corner_case" in cats:
            hit = np.zeros(n, bool)
            method = None
            if scen in SCEN_CONSTRUCTION:
                method = "construction"
                for fr, i in enumerate(idxs):
                    hit[fr] = hit_front_object(
                        inf[i], lambda nm: nm in CONSTRUCTION_PROPS,
                        NEAR_D_STATIC, NEAR_L_STATIC)
            elif scen in SCEN_STATIC_VEH:
                method = "static_veh"
                for fr, i in enumerate(idxs):
                    hit[fr] = hit_front_object(
                        inf[i], is_veh, NEAR_D_STATIC, NEAR_L_STATIC,
                        static_only=True)
            elif scen in SCEN_CUTIN:
                method = "cutin"
                for fr, i in enumerate(idxs):
                    hit[fr] = hit_front_object(
                        inf[i], is_veh, NEAR_D_CUTIN, NEAR_L_CUTIN, cutin=True)
            elif scen in SCEN_RAMP:
                method = "ramp_curve"
                yaws = np.array([float(inf[i].get("ego_yaw", 0.0) or 0.0)
                                 for i in idxs])
                vel = np.array([np.linalg.norm(
                    np.asarray(inf[i].get("ego_vel", [0, 0]), float)[:2])
                    for i in idxs])
                adyaw = np.abs(np.arctan2(np.sin(np.diff(yaws)),
                                          np.cos(np.diff(yaws))))
                hit[1:] = (adyaw > RAMP_YAWRATE) & (vel[1:] > RAMP_MOVE_MIN)
            elif scen in SCEN_HARDBRAKE:
                method = "hardbrake"
                vel = np.array([np.linalg.norm(
                    np.asarray(inf[i].get("ego_vel", [0, 0]), float)[:2])
                    for i in idxs])
                decel = np.zeros(n)
                decel[1:] = vel[:-1] - vel[1:]
                for fr, i in enumerate(idxs):
                    lead = hit_front_object(inf[i], is_veh, NEAR_D_STATIC,
                                            NEAR_L_STATIC)
                    if lead and decel[fr] >= HARDBRAKE_DECEL:
                        hit[fr] = True

            radius = args.w_corner_pad
            segs = merge_intervals(hit, radius, n) if method else []
            if segs:
                pain["corner_case"] = segs
                corner_method = method
            elif trigger_frame >= 0:

                s = max(0, trigger_frame - args.w_corner_pre)
                e = min(n, trigger_frame + args.w_corner + 1)
                pain["corner_case"] = [[s, e]]
                corner_method = (method + "_fallback") if method else "trigger_fallback"


        if "vru_crossing" in cats:
            hit = np.zeros(n, bool)
            for fr, i in enumerate(idxs):
                gb = np.asarray(inf[i].get("gt_boxes", []), dtype=float)
                names = inf[i].get("gt_names", [])
                if gb.ndim != 2 or len(gb) == 0:
                    continue
                for b, nm in zip(gb, names):
                    if not is_vru(nm):
                        continue
                    x, y = b[0], b[1]
                    vx, vy = (b[7], b[8]) if len(b) >= 9 else (0.0, 0.0)
                    spd = np.hypot(vx, vy)
                    if (0.0 <= x <= args.vru_dist and abs(y) <= args.vru_lat
                            and spd >= args.vru_vmin and abs(vy) >= abs(vx)):
                        hit[fr] = True
                        break
            segs = merge_intervals(hit, args.w_vru, n)
            if segs:
                pain["vru_crossing"] = segs


        for c, segs in pain.items():
            pain_frame_counter[c] += sum(e - s for s, e in segs)
        union = np.zeros(n, bool)
        for segs in pain.values():
            for s, e in segs:
                union[s:e] = True
        pain_frac = round(float(union.mean()), 3) if n else 0.0

        for c in cats:
            cat_counter[c] += 1
        if corner_method:
            corner_method_counter[corner_method] += 1
        labels[folder] = dict(
            scenario=scen, cats=cats,
            trigger_frame=trigger_frame, trigger_dist=trigger_dist,
            n_frames=n, pain_frames=pain, pain_frac=pain_frac,
            corner_method=corner_method,
        )

    n_seq = len(labels); n_fr = len(inf)
    print(f"\nsequences={n_seq}  frames={n_fr}")
    print("=== category coverage (seq-level  &  priority frame-level) ===")
    for c in ["intersection_turn", "vru_crossing", "corner_case"]:
        ns = cat_counter[c]
        seq_fr = sum(l["n_frames"] for l in labels.values() if c in l["cats"])
        pf = pain_frame_counter[c]
        print(f"  {c:18s} seqs={ns:4d} ({100*ns/n_seq:5.1f}%)  "
              f"seq_frames={seq_fr:7d}  priority_frames={pf:7d} "
              f"({100*pf/n_fr:5.1f}% of all frames, "
              f"{100*pf/max(seq_fr,1):4.1f}% of seq frames)")
    unc = [f for f, l in labels.items() if not l["cats"]]
    print(f"  {'(uncovered)':18s} seqs={len(unc):4d} ({100*len(unc)/n_seq:5.1f}%)")
    total_pain = sum(round(l["pain_frac"] * l["n_frames"]) for l in labels.values())
    print(f"  unique priority frames ≈ {total_pain} ({100*total_pain/n_fr:.1f}% of all frames)")
    print(f"\n=== corner-case trigger localization ===")
    print(f"  localized<=5m: {trig_ok}   far>5m: {trig_far}   no-xml/no-trigger: {trig_miss_xml}")
    print(f"\n=== corner-case trigger selection ===")
    for m, c in sorted(corner_method_counter.items(), key=lambda x: -x[1]):
        print(f"  {m:24s} {c}")

    json.dump(labels, open(args.out, "w"), indent=0)
    print(f"\nwritten -> {args.out}")


if __name__ == "__main__":
    main()
