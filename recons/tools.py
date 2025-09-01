import os
import re
import numpy as np
import tifffile
import pydicom
import natsort
import json

from crip.utils import *
from crip._typing import *
from crip.io import listDirectory

import xml.etree.ElementTree as ET
from scipy.ndimage import zoom

def imreadDicom_UIH(path: str, dtype=None, attrs: Or[None, Dict[str, Any]] = None) -> NDArray:
    ''' Read DICOM file, return numpy array. Use `attrs` to supplement DICOM tags for non-standard images.
        You should be very careful whether the Rescale is cancelled for CT images.
        Convert dtype when `dtype` is not `None`.
    '''
    dcm = pydicom.dcmread(path)

    if attrs is not None:
        for key in attrs:
            dcm.__setattr__(key, attrs[key])


    if dtype is not None:
        return np.array(dcm.pixel_array).astype(dtype)
    else:
        return np.array(dcm.pixel_array)


def imreadDicoms_UIH(dir_: str, tag=None, **kwargs) -> NDArray:
    ''' Read series of DICOM files in a directory. `kwargs` is forwarded to `imreadDicom`.
    '''
    # 获取目录下所有 DICOM 文件路径
    img_list = [x for x in listDirectory(dir_, style='fullpath') if ".dcm" in x]
    if len(img_list) > 601:
        img_list = img_list[:601]
    print(f"当前协议PN值为601,去除最后一个（后续还需针对修改）")

    # 缓存所有 DICOM 文件内容
    dcm_cache = [pydicom.dcmread(x) for x in img_list]

    # 读取图像数据
    imgs = [np.array(dcm.pixel_array).astype(kwargs.get('dtype', np.float32)) for dcm in dcm_cache]

    # 提取标签
    tagout = []
    for i in tag:
        _, _, repeat_flag = i.split(',')
        if repeat_flag == '1':
            tagout.append([read_dicom_tags_from_cache(dcm, i) for dcm in dcm_cache])
        else:
            tagout.append(read_dicom_tags_from_cache(dcm_cache[0], i))

    return np.array(imgs), tagout


def read_dicom_tags_from_cache(dcm, tag: str) -> Any:
    """
    从缓存的 DICOM 对象中提取指定标签的值。

    :param dcm: 缓存的 DICOM 对象。
    :param tag: DICOM 标签，格式为 'gggg,eeee'。
    :return: 标签对应的值，如果标签不存在，则返回 None。
    """
    group, element, _ = tag.split(',')
    temp = (int(group, 16), int(element, 16))
    return dcm.get(temp).value


def gradual_circular_crop(recon_data, transition_slices=25, max_radius_ratio=0.95):
    """
    渐变圆形裁剪，边缘过渡更自然
    transition_slices: 过渡区域的切片数量
    """
    depth, height, width = recon_data.shape
    result = recon_data.copy()
    
    center = (height // 2, width // 2)
    max_radius = int(min(height, width) * max_radius_ratio // 2)
    
    Y, X = np.ogrid[:height, :width]
    dist_from_center = np.sqrt((X - center[1])**2 + (Y - center[0])**2)
    
    for z in range(depth):
        if z < transition_slices or z > depth - transition_slices - 1:
            # 计算当前切片的半径（渐变）
            if z < transition_slices:
                progress = z / transition_slices
            else:
                progress = (depth - 1 - z) / transition_slices
            
            current_radius = max_radius * progress
            
            # 创建渐变掩模
            mask = dist_from_center <= current_radius
            # 可选：添加平滑过渡
            # transition = np.exp(-((dist_from_center - current_radius) / 5)**2)
            # result[z] = result[z] * transition
            
            result[z, ~mask] = 0
    
    return result



class NumpyEncoder(json.JSONEncoder):
    """ Special json encoder for numpy types """
    def default(self, obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float16, np.float32,
                              np.float64)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)


def auto_concatenate(data_dict, keys_order):
    """
    根据指定的键顺序，将字典的键值对拼接成协议名称。
    特殊处理：如果键是 'rotation'，根据值在结尾添加 '_CW' 或 '_CC'。

    :param data_dict: 包含键值对的字典。
    :param keys_order: 指定的键顺序（列表）。
    :return: 拼接后的字符串。
    """
    result = []
    for key in keys_order:
        if key in data_dict:
            if key == "Rotation":  # 特殊处理 rotation
                suffix = "CW" if data_dict[key] == "CW" else "CC"
                result.append(f"{suffix}")
            elif key == "BA"or key == "SA":
                result.append(f"{key}_{int(data_dict[key]/100)}")
            elif key == "BM":
                result.append(f"{key}_{data_dict[key][0]}")
            else:
                result.append(f"{key}_{int(data_dict[key])}")
    return "_".join(result)



def read_xml_parameters(xml_file_path, param_type, target_name=None):
    """
    通用的XML参数读取函数
    
    参数:
        xml_file_path: XML文件路径
        param_type: 参数类型，如 'WBH'、'AsymmetricKernel' 或 'HUScale'
        target_name: 目标参数名称，如果为None则返回所有参数
    
    返回:
        dict: 包含匹配参数的字典
    """
    tree = ET.parse(xml_file_path)
    root = tree.getroot()
    
    result = {}
    
    # 定义不同参数类型的配置
    param_configs = {
        'WBH': {
            'name_pattern': 'WBHParaName{}',
            'value_patterns': ['WBHParaValueA{}', 'WBHParaValueB{}'],
            'time_pattern': 'CalibTime{}'
        },
        'Scatter': {
            'name_pattern': 'AsymmetricKernelName{}',
            'value_patterns': ['AsymmetricKernelValue{}'],
            'time_pattern': 'CalibTime{}'
        },
        'HUScale': {
            'name_pattern': 'HUScaleName{}',
            'value_patterns': ['HUScaleK{}', 'HUScaleB{}'],
            'time_pattern': 'CalibTime{}'
        }
    }
    
    if param_type not in param_configs:
        raise ValueError(f"不支持的参数类型: {param_type}")
    
    config = param_configs[param_type]
    
    # 遍历所有可能的索引
    for i in range(300):  # 假设最多300个参数
        name_element = root.find(config['name_pattern'].format(i))
        if name_element is None:
            break
            
        # 如果指定了目标名称，只处理匹配的参数
        if target_name is not None and name_element.text != target_name:
            continue
            
        # 提取参数信息
        param_info = {
            'name': name_element.text,
            'index': i
        }
        
        # 提取所有值
        values = []
        for value_pattern in config['value_patterns']:
            value_element = root.find(value_pattern.format(i))
            if value_element is not None:
                values.append(float(value_element.text))
        param_info['values'] = values
        
        # 提取时间戳
        time_element = root.find(config['time_pattern'].format(i))
        if time_element is not None:
            param_info['calibTime'] = time_element.text
            
        result[i] = param_info
    
    return result


def interpolate_scatter_scipy(scatter_data, scale_factor=17):
    """
    使用 scipy 的 zoom 函数进行三次插值
    """
    channels, h, w = scatter_data.shape
    result = np.zeros((channels, 1295, 1295), dtype=np.float32)
    
    for i in range(channels):
        # 对每个通道进行三次插值上采样
        upsampled = zoom(scatter_data[i], scale_factor, order=3)  # order=3 表示三次插值
        print(f"通道 {i} 上采样后形状: {upsampled.shape}")
        
        # 计算中心裁剪区域
        center_h, center_w = upsampled.shape[0] // 2, upsampled.shape[1] // 2
        start_h = center_h - 1295 // 2
        end_h = start_h + 1295
        start_w = center_w - 1295 // 2
        end_w = start_w + 1295
        
        # 裁剪中心区域
        result[i] = upsampled[start_h:end_h, start_w:end_w]
    
    return result