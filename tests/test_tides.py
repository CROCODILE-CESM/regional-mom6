import regional_mom6 as rmom6
import os
import pytest
import xarray as xr
import numpy as np
from mom6_forge.grid import Grid
from regional_mom6.regional_mom6 import prepare_tpxo_tidal_forcing
from regional_mom6.segment import Segment


@pytest.fixture(scope="module")
def dummy_tidal_data():
    nx = 100
    ny = 100
    nc = 15
    nct = 4

    # Define tidal constituents
    con_list = [
        "m2  ",
        "s2  ",
        "n2  ",
        "k2  ",
        "k1  ",
        "o1  ",
        "p1  ",
        "q1  ",
        "mm  ",
        "mf  ",
        "m4  ",
        "mn4 ",
        "ms4 ",
        "2n2 ",
        "s1  ",
    ]
    con_data = np.array([list(con) for con in con_list], dtype="S1")

    # Generate random data for the variables
    lon_z_data = np.tile(np.linspace(-180, 180, nx), (ny, 1)).T
    lat_z_data = np.tile(np.linspace(-90, 90, ny), (nx, 1))
    ha_data = np.random.rand(nc, nx, ny)
    hp_data = np.random.rand(nc, nx, ny) * 360  # Random phases between 0 and 360
    hRe_data = np.random.rand(nc, nx, ny)
    hIm_data = np.random.rand(nc, nx, ny)

    # Create the xarray dataset
    ds_h = xr.Dataset(
        {
            "con": (["nc", "nct"], con_data),
            "lon_z": (["nx", "ny"], lon_z_data),
            "lat_z": (["nx", "ny"], lat_z_data),
            "ha": (["nc", "nx", "ny"], ha_data),
            "hp": (["nc", "nx", "ny"], hp_data),
            "hRe": (["nc", "nx", "ny"], hRe_data),
            "hIm": (["nc", "nx", "ny"], hIm_data),
        },
        coords={
            "nc": np.arange(nc),
            "nct": np.arange(nct),
            "nx": np.arange(nx),
            "ny": np.arange(ny),
        },
        attrs={
            "type": "Fake OTIS tidal elevation file",
            "title": "Fake TPXO9.v1 2018 tidal elevation file",
        },
    )

    # Generate random data for the variables for u_tpxo9.v1
    lon_u_data = (
        np.random.rand(nx, ny) * 360 - 180
    )  # Random longitudes between -180 and 180
    lat_u_data = (
        np.random.rand(nx, ny) * 180 - 90
    )  # Random latitudes between -90 and 90
    lon_v_data = (
        np.random.rand(nx, ny) * 360 - 180
    )  # Random longitudes between -180 and 180
    lat_v_data = (
        np.random.rand(nx, ny) * 180 - 90
    )  # Random latitudes between -90 and 90
    Ua_data = np.random.rand(nc, nx, ny)
    ua_data = np.random.rand(nc, nx, ny)
    up_data = np.random.rand(nc, nx, ny) * 360  # Random phases between 0 and 360
    Va_data = np.random.rand(nc, nx, ny)
    va_data = np.random.rand(nc, nx, ny)
    vp_data = np.random.rand(nc, nx, ny) * 360  # Random phases between 0 and 360
    URe_data = np.random.rand(nc, nx, ny)
    UIm_data = np.random.rand(nc, nx, ny)
    VRe_data = np.random.rand(nc, nx, ny)
    VIm_data = np.random.rand(nc, nx, ny)

    # Create the xarray dataset for u_tpxo9.v1
    ds_u = xr.Dataset(
        {
            "con": (["nc", "nct"], con_data),
            "lon_u": (["nx", "ny"], lon_u_data),
            "lat_u": (["nx", "ny"], lat_u_data),
            "lon_v": (["nx", "ny"], lon_v_data),
            "lat_v": (["nx", "ny"], lat_v_data),
            "Ua": (["nc", "nx", "ny"], Ua_data),
            "ua": (["nc", "nx", "ny"], ua_data),
            "up": (["nc", "nx", "ny"], up_data),
            "Va": (["nc", "nx", "ny"], Va_data),
            "va": (["nc", "nx", "ny"], va_data),
            "vp": (["nc", "nx", "ny"], vp_data),
            "URe": (["nc", "nx", "ny"], URe_data),
            "UIm": (["nc", "nx", "ny"], UIm_data),
            "VRe": (["nc", "nx", "ny"], VRe_data),
            "VIm": (["nc", "nx", "ny"], VIm_data),
        },
        coords={
            "nc": np.arange(nc),
            "nct": np.arange(nct),
            "nx": np.arange(nx),
            "ny": np.arange(ny),
        },
        attrs={
            "type": "Fake OTIS tidal transport file",
            "title": "Fake TPXO9.v1 2018 WE/SN transports/currents file",
        },
    )

    return ds_h, ds_u


def test_tides(dummy_tidal_data, tmp_path):
    """
    Test setup_boundary_tides function.
    """
    expt_name = "testing"

    expt = rmom6.experiment.create_empty(
        expt_name=expt_name,
        mom_input_dir=tmp_path,
        mom_run_dir=tmp_path,
    )
    # Generate Fake Tidal Data
    ds_h, ds_u = dummy_tidal_data

    # Save to Fake Folder
    ds_h.to_netcdf(tmp_path / "h_fake_tidal_data.nc")
    ds_u.to_netcdf(tmp_path / "u_fake_tidal_data.nc")

    # Set other required variables needed in setup_tides

    # Lat Long
    expt.longitude_extent = (-5, 5)
    expt.latitude_extent = (0, 30)
    # Grid Type
    expt.hgrid_type = "even_spacing"
    # Dates
    expt.date_range = ("2000-01-01", "2000-01-02")
    expt.segments = {}
    # Generate Hgrid Data
    expt.resolution = 0.1
    expt._make_hgrid()  # sets `expt.m6f_hgrid`; `expt.hgrid` derives from it
    # Create Forcing Folder
    os.makedirs(tmp_path / "forcing", exist_ok=True)

    expt.setup_boundary_tides(
        tmp_path / "h_fake_tidal_data.nc",
        tmp_path / "u_fake_tidal_data.nc",
    )


def test_tides_across_the_tpxo_seam(tmp_path):
    """A west boundary between TPXO's last and first columns gets the tide, not
    zeros: TPXO has no column at 0 deg, so the regridders must wrap."""
    nx, ny = 180, 90  # 2 deg, lon 2..360 like TPXO's own grid
    lon = np.broadcast_to(2.0 * (np.arange(nx) + 1.0)[:, None], (nx, ny))
    lat = np.broadcast_to(-89.0 + 2.0 * np.arange(ny)[None, :], (nx, ny))

    def field(value):
        return ("nc", "nx", "ny"), np.full((1, nx, ny), value)

    def coords(*names):
        return {name: (("nx", "ny"), lon if "lon" in name else lat) for name in names}

    xr.Dataset(
        {"ha": field(0.5), "hp": field(40.0)}, coords=coords("lon_z", "lat_z")
    ).to_netcdf(tmp_path / "h.nc")
    xr.Dataset(
        {"ua": field(10.0), "up": field(20.0), "va": field(6.0), "vp": field(110.0)},
        coords=coords("lon_u", "lat_u", "lon_v", "lat_v"),
    ).to_netcdf(tmp_path / "u.nc")

    h, u, v = prepare_tpxo_tidal_forcing(tmp_path / "h.nc", tmp_path / "u.nc", ["M2"])
    grid = Grid(
        lenx=1.0, leny=1.0, resolution=0.1, xstart=0.5, ystart=-4.0, name="seam"
    )
    segment = Segment.cardinal(grid.supergrid.to_ds(), "west", "segment_001")
    segment.regrid_tides(v, u, h, None, tmp_path, "2020-01-01")

    zamp = xr.open_dataset(tmp_path / "tz_segment_001.nc")["zamp_segment_001"]
    uamp = xr.open_dataset(tmp_path / "tu_segment_001.nc")["uamp_segment_001"]
    assert np.allclose(zamp, 0.5)
    assert np.allclose(uamp, 0.1)
