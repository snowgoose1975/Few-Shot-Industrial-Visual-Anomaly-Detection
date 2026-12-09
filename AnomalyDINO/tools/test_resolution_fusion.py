"""Check crop geometry and deterministic fusion without a backbone or GPU."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from evaluate_resolution_fusion import restore,resized_shape,fuse_pixel

maps={224:np.array([[0.,1.],[4.,7.]]),448:np.array([[2.,2.],[0.,6.]]),896:np.array([[4.,3.],[2.,5.]])}
np.testing.assert_allclose(fuse_pixel(maps,'pixel_mean_3'),[[2.,2.],[2.,6.]])
np.testing.assert_allclose(fuse_pixel(maps,'pixel_median_3'),[[2.,2.],[2.,6.]])
for res in [224,448,896]:
    assert fuse_pixel(maps,f'single_{res}') is maps[res]

# Without trailing crop, the corrected mapping equals the historical resize.
for shape in [(112,168),(168,112),(112,112)]:
    rh,rw=resized_shape(*shape,224)
    patch=np.random.default_rng(0).random((rh//14,rw//14))
    np.testing.assert_allclose(restore(patch,shape,224,'crop_aligned'),
                               restore(patch,shape,224,'legacy'),atol=1e-10,rtol=1e-10)

# Cropped grids must preserve actual token-center coordinates, rather than
# stretching the cropped region to cover the original right/bottom boundary.
for shape in [(1176,1274),(1274,1176)]:
    for resolution in [224,448,896]:
        rh,rw=resized_shape(*shape,resolution)
        patch=np.zeros((rh//14,rw//14),dtype=np.float64)
        iy,ix=10,10;patch[iy,ix]=1
        restored=restore(patch,shape,resolution,'crop_aligned')
        y,x=np.unravel_index(restored.argmax(),restored.shape)
        expected_y=(iy+.5)*14*shape[0]/rh-.5
        expected_x=(ix+.5)*14*shape[1]/rw-.5
        assert abs(x-expected_x)<=1.5,(shape,resolution,x,expected_x)
        assert abs(y-expected_y)<=1.5,(shape,resolution,y,expected_y)
print('Fusion arithmetic, no-crop equivalence and crop-coordinate tests passed.')
