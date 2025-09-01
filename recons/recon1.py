
#tag映射表
DICOM_TAG_MAP = {
    'DD': '0069,1ae5,0',
    'KV': '0018,0060,0',
    'FT': '0069,1ae4,0',
    'SA': '0069,1ad7,0',
    'PN': '0069,1ae2,0',
    'FS': '0069,1546,0',
    'BM': '0018,701A,0',
    'SL': '0069,1b09,0',
    'BA': '0069,1bc5,0',
    'Rotation':'0018,1140,0',
    'SG': '0069,1424,0',
    'FW': "0069,1A6D,0",
    'mAs': '0069,1529,1',
    "Tablet": "0018,702A,0",
    'Device': "0008,1090,0",
    'Columns': '0028,0011,0',
    'Rows': '0028,0010,0',
}
'''末尾为0表示所有dcm相同，为1表示所有dcm不同'''

##直接读取原始投影图------------------------------------------------------
import crip.io as cio
from tools import imreadDicoms_UIH
import numpy as np

Readtag = ['DD', 'KV', 'FT', 'SA', 'PN', 'FS', 'BM', 'SL', 'BA', 'Rotation', 'SG', 'mAs','FW','Tablet',"Device","Columns","Rows"]
tags = {}
raw_data,temptag= imreadDicoms_UIH(r"/home/ats/public/recons/2/1.2.156.112605.64715488138.250616020447.3.14388.71031",tag=[DICOM_TAG_MAP[t] for t in Readtag])
for i in range(len(Readtag)):
    tags[Readtag[i]] = temptag[i]
tags['SIN'] = 0

# raw_data = np.flip(raw_data, axis=2).astype(np.float32)
# cio.imwriteRaw(raw_data, r'sgm/allsgm.raw')

#散射校正文件生成-----------------------------------------------------------------

# import crip.io as cio
# import os
# import os.path as osp
# import numpy as np
# from tools import interpolate_scatter_scipy
# import glob
# from tqdm import tqdm


# # Scatter = cio.imreadRaw(r'/home/ats/public/recons/Calibration/scatter/feitian_thales/ScatterCorrection_DD_0_KV_90_FT_0_SG_0.raw',h=37*159,w=159,dtype=np.float32)
# # Scatter = Scatter.reshape(37,159,159)

# # cio.imwriteTiff(Scatter, r'/home/ats/public/recons/out/scatter.tif')

# input_folder = r'/home/ats/public/recons/Calibration/scatter/feitian_iray'
# output_folder = r'/home/ats/public/recons/Calibration/scatter/feitian_iray_300um'

# # 创建输出文件夹
# os.makedirs(output_folder, exist_ok=True)
# print(f"输出文件夹已创建: {output_folder}")

# # 查找所有 .raw 文件
# pattern = osp.join(input_folder, "*.raw")
# raw_files = glob.glob(pattern)

# print(f"找到 {len(raw_files)} 个 .raw 文件")

# # 统计信息
# success_count = 0
# error_count = 0
# error_files = []

# # 使用 tqdm 显示进度条
# for file_path in tqdm(raw_files, desc="处理散射校正文件"):
#     try:
#         # 获取文件名（不含路径）
#         filename = osp.basename(file_path)
#         filename_without_ext = osp.splitext(filename)[0]
        
#         print(f"\n正在处理: {filename}")
        
#         # 读取原始散射数据
#         scatter_data = cio.imreadRaw(file_path, h=37*159, w=159, dtype=np.float32)
#         scatter_data = scatter_data.reshape(37, 159, 159)
        
#         print(f"  原始形状: {scatter_data.shape}")
#         print(f"  数据范围: {np.min(scatter_data):.6f} ~ {np.max(scatter_data):.6f}")
        
#         # 进行插值处理
#         processed_data = interpolate_scatter_scipy(scatter_data, scale_factor=17)
        
#         print(f"  处理后形状: {processed_data.shape}")
#         print(f"  处理后范围: {np.min(processed_data):.6f} ~ {np.max(processed_data):.6f}")
        
#         # 保存处理后的数据
#         output_raw_path = osp.join(output_folder, filename)
#         output_tiff_path = osp.join(output_folder, f"{filename_without_ext}.tif")
        
#         # 保存为 .raw 文件
#         cio.imwriteRaw(processed_data, output_raw_path)
        
#         # 保存为 .tif 文件（便于查看）
#         cio.imwriteTiff(processed_data, output_tiff_path)
        
#         print(f"  ✓ 成功保存到: {filename}")
#         success_count += 1
        
#     except Exception as e:
#         print(f"  ✗ 处理失败: {filename}")
#         print(f"    错误信息: {str(e)}")
#         error_count += 1
#         error_files.append(filename)
#         continue

# # 输出处理结果统计
# print(f"\n" + "="*60)
# print(f"批量处理完成!")
# print(f"总文件数: {len(raw_files)}")
# print(f"成功处理: {success_count}")
# print(f"处理失败: {error_count}")

# if error_files:
#     print(f"\n失败文件列表:")
#     for error_file in error_files:
#         print(f"  - {error_file}")

# print(f"\n处理后的文件保存在: {output_folder}")

##空气校正读取测试-----------------------------------------------
# import crip.io as cio
# import os.path as osp
# import numpy as np

# filename = r"DD_0_SA_200_KV_110_FS_1_FT_0_BM_2_FW_4_SL_1_SG_1_BA_-110_SIN_0_CW"
# aircalibration = cio.imreadRaws(r'/home/ats/public/recons/Calibration/LogTemplate/DD_0_SA_200_KV_110_FS_1_FT_0_BM_2_FW_4_SL_1_SG_1_BA_-110_SIN_0_CW',h=952,w=1294,dtype=np.uint16)
# aircalibration = np.squeeze(aircalibration,axis=1).astype(np.float32)*10
# print(np.sum(aircalibration[0])/952/1294)

# print(np.max(aircalibration))

##硬化校正读取测试-------------------------------------------------
# from tools import read_xml_parameters
# xml_filt = r"/home/ats/public/recons/Calibration/config_HUScale.xml"
# target_name = "HUScale_DD_0_KV_120_FS_1_FT_2_BM_4_SL_2_SG_0"
# huscale_params = read_xml_parameters(xml_filt, 'HUScale', target_name)
# for index, param in huscale_params.items():
#     k_value = param['values'][0]  # K值
#     b_value = param['values'][1]  # B值
#     print(f"K值: {k_value}, B值: {b_value}")

##从校正结果raw以生成符合对应要求的原始正弦图-----------------------------------------------------
# import numpy as np
# import crip.io as cio
# K = cio.imreadRaws(r'/home/ats/public/recons/ProWBH',h=952,w=1294)
# K = np.squeeze(K,axis=1)
# cio.imwriteRaw(K, r'sgm/sgm.raw')
# cio.imwriteTiff(K, r'/home/ats/public/recons/out/sgm.tif')

# 读取Pmatrix进行验证-----------------------------------------------------
# import numpy as np
# import crip.io as cio
# import json5
# import json
# from tools import NumpyEncoder

# P = cio.imreadRaw(r'/home/ats/public/recons/Calibration/PMatrix/PMatrix_DD_0_SA_200_PN_601_FS_1_BM_2_SL_1_BA_-110_SIN_0_CW.raw',h=601,w=12)
# P = P.T.reshape(4,3,601).transpose(2,1,0)
# pMatrix_file = dict(Value=P.flatten())
# with open(r'test.jsonc', 'w') as f:
#     f.write(json.dumps(pMatrix_file, cls=NumpyEncoder))

##runFBP-----------------------------------------------------
from run_mgfbp import run_mgfbp
import numpy as np
out = run_mgfbp(r"config_mgfbp_recon_from_dcm.jsonc",tags) #not clip


##save as dicoms---------------------------------------------
# import os
# import numpy as np
# import pydicom
# import os.path as osp
# from tools import gradual_circular_crop
# out = np.clip(out,0,4000)
# out = gradual_circular_crop(out, transition_slices=15, max_radius_ratio=1)
# path = r"/home/ats/public/recons/2/1.2.156.112605.64715488138.250616020511.3.19236.12682/1.2.156.112605.64715488138.250616020511.6.19236.42783.dcm"  # 替换为你的参考 DICOM 文件路径
# dcm = pydicom.dcmread(path)
# save_path = osp.join(r"/home/ats/public/recons/out", "dicom_files")  # 替换为你的输出目录
# os.makedirs(save_path, exist_ok=True)

# print(f"保存地址为{save_path}")

# for i in range(out.shape[0]):  # 遍历第一个维度
#     img = out[i, :, :].astype(np.uint16)  # 获取当前帧并转换为 uint16
#     dcm.PixelData = img.tobytes()  # 更新 PixelData
#     dcm.InstanceNumber = i + 1  # 设置 InstanceNumber
#     dcm.SOPInstanceUID = pydicom.uid.generate_uid()  # 生成唯一的 SOPInstanceUID
#     dcm.save_as(osp.join(save_path, f"slice_{i + 1:03d}.dcm"))  # 保存为 DICOM 文件

# print("保存完毕")



