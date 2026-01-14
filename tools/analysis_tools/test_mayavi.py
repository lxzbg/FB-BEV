from traits.etsconfig.api import ETSConfig
ETSConfig.toolkit = 'qt'

import numpy as np
from mayavi import mlab

# 强制关闭 offscreen
mlab.options.offscreen = False

N = 1000
x = np.random.randn(N)
y = np.random.randn(N)
z = np.random.randn(N)

mlab.figure(bgcolor=(1, 1, 1), size=(800, 600))
mlab.points3d(
    x, y, z,
    z,
    mode='sphere',
    scale_factor=0.1,
    colormap='jet'
)

mlab.axes()
mlab.orientation_axes()
mlab.show()
