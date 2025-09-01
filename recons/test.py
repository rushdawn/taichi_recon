import numpy as np
import crip.io as cio
K = cio.imreadRaws(r'/home/ats/public/recons/ProWBH',h=1294,w=952)
K = np.squeeze(K,axis=1)
K = K[0]
print(K.shape)
# cio.imwriteRaw(K, r'sgm/sgm.raw')
# cio.imwriteTiff(K, r'sgm/sgm.tif')
cio.imwriteTiff(K, r'/home/ats/public/recons/out/sgm.tif')
