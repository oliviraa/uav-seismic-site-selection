"""Independent labels: analytic derivatives and Python Counter, no tested modules."""
from collections import Counter
import math
import numpy as np


def derivatives(region, x, y):
    p = region["terrain"]
    tx = math.tan(math.radians(p["base_slope_x_deg"]))
    if p["model"] == "smooth_dunes_and_east_rising_terrain":
        kx, ky = 2*np.pi/p["wavelength_x_m"], 2*np.pi/p["wavelength_y_m"]
        u = (x-p["rise_center_m"])/p["rise_width_m"]
        zx = tx+p["amplitude_m"]*kx*np.cos(kx*x)*np.cos(ky*y)+p["rise_gradient"]/(1+np.exp(-u))
        zy = -p["amplitude_m"]*ky*np.sin(kx*x)*np.sin(ky*y)
        return zx,zy
    if p["model"] == "river_valley_and_north_rising_terrain":
        q = (x-p["valley_center_x_m"])/p["valley_width_m"]
        u = (y-p["rise_center_m"])/p["rise_width_m"]
        zx = tx+p["valley_depth_m"]*q/p["valley_width_m"]*np.exp(-q*q/2)
        zy = math.tan(math.radians(p["base_slope_y_deg"]))+p["rise_gradient"]/(1+np.exp(-u))
        return zx,zy
    raise ValueError(p["model"])


def slope_map(region, x, y):
    zx,zy = derivatives(region,x,y)
    return np.degrees(np.arctan(np.hypot(zx,zy)))


def labels(sample, region, config, whitelist):
    w = sample["window"]
    x,y = np.meshgrid(w["xs"],w["ys"])
    mean = float(slope_map(region["spec"],x,y).mean())
    counts = Counter(int(v) for v in w["soil"].ravel())
    leader = min(counts,key=lambda k:(-counts[k],k))
    strict = counts[leader]*2 > sum(counts.values())
    dominant = leader if strict else None
    s_pass = mean < config["slope_threshold_deg"]
    t_pass = strict and dominant in whitelist
    v_pass = sample["vegetation_reference"] < config["vegetation_threshold"]
    return dict(slope_reference_deg=mean,slope_reference_pass=s_pass,
        soil_reference_leading_code=leader,soil_reference_code=dominant,
        soil_reference_count=counts[leader],soil_reference_ratio=counts[leader]/49,
        soil_reference_has_majority=strict,soil_reference_pass=t_pass,
        soil_reference_histogram={str(k):counts[k] for k in sorted(counts)},
        vegetation_reference_cover=sample["vegetation_reference"],
        vegetation_reference_pass=v_pass,target_reference=s_pass and t_pass and v_pass,
        slope_reference_source="analytic_derivatives_of_designed_surface",
        soil_reference_source="designed_spatial_map_independent_counter",
        vegetation_reference_source="user_manual_grid_coverage_csv",
        simulated_label_review_status="specification_and_program_audited_no_human_measurement",
        vegetation_review_status="user_supplied_manual_label_original_grid_protocol_not_provided",
        human_reviewer="",noise_enabled=False,noisy_run_status="not_run")
