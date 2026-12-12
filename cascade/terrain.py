"""Analytic terrain, soil-map helpers and window alignment from the experiment source."""
import math
import numpy as np

def height(region, x, y):
    """Analytic height in meters; complex arguments supported for derivative audit."""
    p = region["terrain"]
    tx = math.tan(math.radians(p["base_slope_x_deg"]))
    if p["model"] == "smooth_dunes_and_east_rising_terrain":
        kx, ky = 2*np.pi/p["wavelength_x_m"], 2*np.pi/p["wavelength_y_m"]
        u = (x-p["rise_center_m"])/p["rise_width_m"]
        return p["z0_m"] + tx*x + p["amplitude_m"]*np.sin(kx*x)*np.cos(ky*y) + p["rise_gradient"]*p["rise_width_m"]*np.log1p(np.exp(u))
    if p["model"] == "river_valley_and_north_rising_terrain":
        ty = math.tan(math.radians(p["base_slope_y_deg"]))
        q = (x-p["valley_center_x_m"])/p["valley_width_m"]
        u = (y-p["rise_center_m"])/p["rise_width_m"]
        return p["z0_m"]+tx*x+ty*y-p["valley_depth_m"]*np.exp(-q*q/2)+p["rise_gradient"]*p["rise_width_m"]*np.log1p(np.exp(u))
    raise ValueError(p["model"])

def cell_axis(side_m, resolution_m):
    n = int(round(side_m/resolution_m))
    if not math.isclose(n*resolution_m, side_m):
        raise ValueError("Map size must be an integer number of cells")
    return (np.arange(n)-(n-1)/2)*resolution_m

def ellipse_score(patch, x, y):
    return ((x-patch["center_x_m"])/patch["radius_x_m"])**2 + ((y-patch["center_y_m"])/patch["radius_y_m"])**2

def soil_codes(region, patch_specs, x, y):
    """Designed categorical map. Earlier patches have priority."""
    result = np.full(np.broadcast_shapes(np.shape(x), np.shape(y)), region["soil"]["background_code"], dtype=np.int32)
    unassigned = np.ones(result.shape, dtype=bool)
    for p in patch_specs:
        mask = unassigned & (ellipse_score(p, x, y) <= p["score_cutoff"])
        result[mask] = p["code"]
        unassigned[mask] = False
    return result

def bind_window(region, config, point):
    """Snap macro-window center to the nearest soil cell (ties toward +axis)."""
    soil_axis = region["soil_axis"]
    r = config["soil_resolution_m"]
    col = int(math.floor((point["x_m"]-soil_axis[0])/r+0.5))
    row = int(math.floor((point["y_m"]-soil_axis[0])/r+0.5))
    cx, cy = float(soil_axis[col]), float(soil_axis[row])
    side = config["window_side_m"]
    nsoil, ndem = int(side/r), int(side/config["dem_resolution_m"])
    if nsoil % 2 != 1 or ndem % 2 != 1:
        raise ValueError("Odd-sized concentric windows required")
    sr, sc = row-nsoil//2, col-nsoil//2
    daxis = region["dem_axis"]
    dc, dr = int(np.argmin(abs(daxis-cx))), int(np.argmin(abs(daxis-cy)))
    assert abs(daxis[dc]-cx) < 1e-8 and abs(daxis[dr]-cy) < 1e-8
    drow, dcol = dr-ndem//2, dc-ndem//2
    assert min(sr,sc,drow,dcol) >= 0
    sw = region["soil"][sr:sr+nsoil, sc:sc+nsoil]
    dw = region["dem"][drow:drow+ndem, dcol:dcol+ndem]
    assert sw.shape == (nsoil,nsoil) and dw.shape == (ndem,ndem)
    xs, ys = daxis[dcol:dcol+ndem], daxis[drow:drow+ndem]
    return dict(dem=dw,soil=sw,xs=xs,ys=ys,
        soil_row_start=sr,soil_col_start=sc,dem_row_start=drow,dem_col_start=dcol,
        window_center_x_m=cx,window_center_y_m=cy,
        center_offset_m=math.hypot(cx-point["x_m"],cy-point["y_m"]))
