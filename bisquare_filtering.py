#%%
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import convolve
from constants import LST_DIR, HANSEN_DIR
import dask
from ufuncs import local_cluster, _load_canopy_cover_and_loss
import os
PIXEL_BANDWIDTH = 40


def bisquare_filter(block, bandwidth=PIXEL_BANDWIDTH):
    """
    bisquare kernel filter specifically for the time*lat*lon chunked 
    data, designed to be given to map_overlap
    """

    def bisquare_kernel(bandwidth):
        y, x = np.mgrid[-bandwidth:bandwidth+1, -bandwidth:bandwidth+1]
        distance = np.sqrt(x**2 + y**2)

        kernel = np.where(distance <= bandwidth, 
                        (1 - (distance / bandwidth) ** 2) ** 2, 
                        0)

        kernel = kernel.astype(np.float32)
        return kernel

    

    kernel = bisquare_kernel(bandwidth)

    valid = np.isfinite(block)
    values = np.where(valid, block, 0)

    weights = kernel[None, :, :]


    value_weight = convolve(values, weights, 
                            mode='constant', cval=0)
    valid_weight = convolve(valid.astype(np.float32), weights, 
                            mode='constant', cval=0)

    result = np.full(block.shape, np.nan, dtype=np.float32)
    np.divide(value_weight, valid_weight, out=result, where=valid_weight > 0)

    return result


in_ds = xr.open_zarr(LST_DIR+'day/regridded_rechunked.zarr')
var_name = 'LST'

def bisquare_filter_zarr(in_ds, var_name, 
                         bandwidth, 
                         output_path):


    da = in_ds[var_name]
    filtered = dask.array.overlap.map_overlap(bisquare_filter,
                            
                            da.data,
                            depth={0: 0, 1: bandwidth, 2: bandwidth},
                            bandwidth=bandwidth,
                            boundary='none', dtype=np.float32,
                            trim=True, allow_rechunk=False)

    result = xr.DataArray(
        filtered,
        dims=da.dims,
        coords=da.coords,
        name=var_name
    )

    result_ds = result.to_dataset()
    result_ds.to_zarr(output_path, mode='w', consolidated=True,
                      encoding={var_name: {'dtype': 'float32'}})

#%%
if __name__ == "__main__":
    with local_cluster(n_workers=8, threads_per_worker=8, memory_limit='80GB',
                        dashboard_address=':5633',
                        suppress_dask_warnings=False) as client:

        # for pixel_bandwidth in [10, 20, 40, 80, 160]:
        # for pixel_bandwidth in [5, 15]:

        #     output_path = LST_DIR+f'day/filtered/LST_bisquare_filtered_{pixel_bandwidth}px.zarr'
        #     if os.path.exists(output_path):
        #         print(f"Output path {output_path} already exists. Skipping.")
        #         continue
        #     bisquare_filter_zarr(
        #         xr.open_zarr(LST_DIR+'day/regridded_rechunked.zarr'),                  
        #         var_name='LST', 
        #         bandwidth=pixel_bandwidth,
        #         output_path=output_path
        #         )

        cc, cc_loss = _load_canopy_cover_and_loss()
        bisquare_filter_zarr(
                    cc_loss.to_dataset(name='cc_loss'),                  
                    var_name='cc_loss', 
                    bandwidth=PIXEL_BANDWIDTH,
                    output_path=HANSEN_DIR+f'cc_loss_bisquare_filtered_{PIXEL_BANDWIDTH}px.zarr'
                    )

        # bisquare_filter_zarr(
        #                     cc_loss.to_dataset(name='cc_loss'),                  
        #                     var_name='cc_loss', 
        #                     bandwidth=PIXEL_BANDWIDTH,
        #                     output_path=HANSEN_DIR+f'cc_loss_bisquare_filtered_{PIXEL_BANDWIDTH}px.zarr'
        #                     )
                
        
        