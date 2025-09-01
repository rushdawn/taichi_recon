import taichi as ti
import numpy as np
from scipy.ndimage import zoom

@ti.kernel
def downsample_projection(
    src: ti.template(),
    dst: ti.template(),
    views: ti.i32,
    src_h: ti.i32,
    src_w: ti.i32,
    dst_h: ti.i32,
    dst_w: ti.i32,
    scale: ti.i32
):
    """
    下采样投影数据，16倍下采样：1294x952 -> 80x59
    """
    for v, h, w in ti.ndrange(views, dst_h, dst_w):
        total = 0.0
        count = 0
        
        # 计算源图像中的对应区域
        start_h = h * scale
        end_h = ti.min(start_h + scale, src_h)
        start_w = w * scale
        end_w = ti.min(start_w + scale, src_w)
        
        # 对区域内的像素求平均
        for sh in range(start_h, end_h):
            for sw in range(start_w, end_w):
                total += src[v, sh, sw]
                count += 1
        
        if count > 0:
            dst[v, h, w] = total / count
        else:
            dst[v, h, w] = 0.0

@ti.kernel
def calculate_water_thickness_downsampled(
    air_corrected: ti.template(),
    projection: ti.template(),
    water_thickness: ti.template(),
    mu_water: ti.f32,
    views: ti.i32,
    height: ti.i32,
    width: ti.i32
):
    """
    计算下采样后的等效水厚
    """
    for v, h, w in ti.ndrange(views, height, width):
        if projection[v, h, w] > 1e-8 and air_corrected[v, h, w] > 1e-8:
            ratio = air_corrected[v, h, w] / projection[v, h, w]
            if ratio > 1e-8:
                water_thickness[v, h, w] = (1.0 / mu_water) * ti.log(ratio)
            else:
                water_thickness[v, h, w] = 0.0
        else:
            water_thickness[v, h, w] = 0.0

@ti.kernel
def create_asymmetric_kernel_efficient(
    water_thickness: ti.template(),
    scatter_kernels: ti.template(),
    asymmetric_kernel: ti.template(),
    center_v: ti.i32,
    center_h: ti.i32,
    center_w: ti.i32,
    asymmetry_coeff: ti.f32,
    kernel_depth: ti.i32,
    kernel_size: ti.i32,
    img_height: ti.i32,
    img_width: ti.i32
):
    """
    高效创建非对称核
    """
    # 获取中心点的等效水厚
    center_thickness = water_thickness[center_v, center_h, center_w]
    
    # 将水厚映射到核索引 (1-37cm -> 0-36)
    thickness_idx = center_thickness - 1.0
    thickness_idx = ti.max(0.0, ti.min(thickness_idx, kernel_depth - 1.0001))
    
    # 线性插值获取基础对称核
    idx0 = ti.cast(ti.floor(thickness_idx), ti.i32)
    idx1 = ti.min(idx0 + 1, kernel_depth - 1)
    alpha = thickness_idx - idx0
    
    half_kernel = kernel_size // 2
    
    for i, j in ti.ndrange(kernel_size, kernel_size):
        # 获取基础对称核值
        if idx0 == idx1:
            base_value = scatter_kernels[idx0, i, j]
        else:
            base_value = (1.0 - alpha) * scatter_kernels[idx0, i, j] + \
                        alpha * scatter_kernels[idx1, i, j]
        
        # 计算在水厚图中的对应位置
        curr_h = center_h + i - half_kernel
        curr_w = center_w + j - half_kernel
        
        # 边界检查并应用非对称性调整
        if 0 <= curr_h < img_height and 0 <= curr_w < img_width:
            curr_thickness = water_thickness[center_v, curr_h, curr_w]
            thickness_diff = curr_thickness - center_thickness
            asymmetry_factor = 1.0 - asymmetry_coeff * thickness_diff
            asymmetric_kernel[i, j] = base_value * asymmetry_factor
        else:
            asymmetric_kernel[i, j] = base_value

@ti.kernel
def compute_scatter_for_pixel(
    projection: ti.template(),
    asymmetric_kernel: ti.template(),
    scatter_map: ti.template(),
    view_idx: ti.i32,
    center_h: ti.i32,
    center_w: ti.i32,
    kernel_size: ti.i32,
    img_height: ti.i32,
    img_width: ti.i32
):
    """
    为单个像素计算散射值
    """
    half_kernel = kernel_size // 2
    scatter_sum = 0.0
    kernel_sum = 0.0
    
    # 与非对称核卷积
    for ki, kj in ti.ndrange(kernel_size, kernel_size):
        img_h = center_h + ki - half_kernel
        img_w = center_w + kj - half_kernel
        
        if 0 <= img_h < img_height and 0 <= img_w < img_width:
            kernel_value = asymmetric_kernel[ki, kj]
            scatter_sum += projection[view_idx, img_h, img_w] * kernel_value
            kernel_sum += kernel_value
    
    # 归一化并存储
    if kernel_sum > 1e-8:
        scatter_map[view_idx, center_h, center_w] = scatter_sum / kernel_sum
    else:
        scatter_map[view_idx, center_h, center_w] = 0.0

def upsample_scatter_map(scatter_map_low, target_shape):
    """
    使用三次插值将散射图上采样回原始分辨率
    """
    # 如果输入是ti.field，先转换为numpy
    if hasattr(scatter_map_low, 'to_numpy'):
        scatter_map_low_np = scatter_map_low.to_numpy()
    else:
        scatter_map_low_np = scatter_map_low
    
    views, low_h, low_w = scatter_map_low_np.shape
    target_h, target_w = target_shape[1], target_shape[2]
    
    # 计算缩放因子
    scale_h = target_h / low_h
    scale_w = target_w / low_w
    
    scatter_map_high = np.zeros((views, target_h, target_w), dtype=np.float32)
    
    for v in range(views):
        # 使用scipy的zoom进行三次插值
        scatter_map_high[v] = zoom(scatter_map_low_np[v], (scale_h, scale_w), order=3)
    
    return scatter_map_high

@ti.data_oriented
class EfficientScatterCorrection:
    def __init__(self, mu_water=0.206, asymmetry_coeff=0.1, downsample_factor=16):
        """
        高效散射校正类
        
        Args:
            mu_water: 水的线性衰减系数
            asymmetry_coeff: 非对称性系数
            downsample_factor: 下采样因子
        """
        self.mu_water = mu_water
        self.asymmetry_coeff = asymmetry_coeff
        self.downsample_factor = downsample_factor
        
        # Taichi字段
        self.air_corrected_low = None
        self.projection_low = None
        self.water_thickness_low = None
        self.asymmetric_kernel = None
        self.scatter_map_low = None
        
    def initialize_fields(self, views, orig_h, orig_w, kernel_size):
        """初始化Taichi字段"""
        # 计算下采样后的尺寸
        low_h = orig_h // self.downsample_factor  # 1294 // 16 = 80 (取整)
        low_w = orig_w // self.downsample_factor  # 952 // 16 = 59 (取整)
        
        self.air_corrected_low = ti.field(dtype=ti.f32, shape=(views, low_h, low_w))
        self.projection_low = ti.field(dtype=ti.f32, shape=(views, low_h, low_w))
        self.water_thickness_low = ti.field(dtype=ti.f32, shape=(views, low_h, low_w))
        self.asymmetric_kernel = ti.field(dtype=ti.f32, shape=(kernel_size, kernel_size))
        self.scatter_map_low = ti.field(dtype=ti.f32, shape=(views, low_h, low_w))
        
        return low_h, low_w
    
    def correct_scatter_efficient(self, air_corrected, projection, scatter_kernels):
        """
        高效散射校正主函数
        
        Args:
            air_corrected: 空气校正投影 ti.field (601, 1294, 952)
            projection: 原始投影 ti.field (601, 1294, 952)
            scatter_kernels: 散射核 ti.field (37, 80, 80)
        
        Returns:
            corrected_projection: 散射校正后的投影 (numpy array)
        """
        # 从ti.field获取形状信息
        views, orig_h, orig_w = air_corrected.shape
        kernel_depth, kernel_size, _ = scatter_kernels.shape
        
        print(f"原始数据形状: ({views}, {orig_h}, {orig_w})")
        print(f"散射核形状: ({kernel_depth}, {kernel_size}, {kernel_size})")
        
        # 初始化字段
        low_h, low_w = self.initialize_fields(views, orig_h, orig_w, kernel_size)
        print(f"下采样后形状: ({views}, {low_h}, {low_w})")
        
        # 步骤1: 下采样
        print("步骤1: 下采样...")
        downsample_projection(
            air_corrected, self.air_corrected_low,
            views, orig_h, orig_w, low_h, low_w, self.downsample_factor
        )
        downsample_projection(
            projection, self.projection_low,
            views, orig_h, orig_w, low_h, low_w, self.downsample_factor
        )
        
        # 步骤2: 计算等效水厚
        print("步骤2: 计算等效水厚...")
        calculate_water_thickness_downsampled(
            self.air_corrected_low, self.projection_low, self.water_thickness_low,
            self.mu_water, views, low_h, low_w
        )
        
        # 步骤3: 为每个像素计算散射
        print("步骤3: 计算散射图...")
        self._compute_scatter_map(views, low_h, low_w, scatter_kernels, kernel_depth, kernel_size)
        
        # 步骤4: 上采样散射图
        print("步骤4: 上采样散射图...")
        scatter_map_high = upsample_scatter_map(self.scatter_map_low, (views, orig_h, orig_w))
        
        # 步骤5: 应用散射校正
        print("步骤5: 应用散射校正...")
        projection_np = projection.to_numpy()
        corrected_projection = projection_np - scatter_map_high
        
        print("散射校正完成!")
        print(f"校正前投影范围: [{np.min(projection_np):.6f}, {np.max(projection_np):.6f}]")
        print(f"散射估计范围: [{np.min(scatter_map_high):.6f}, {np.max(scatter_map_high):.6f}]")
        print(f"校正后投影范围: [{np.min(corrected_projection):.6f}, {np.max(corrected_projection):.6f}]")
        
        return corrected_projection, scatter_map_high, self.water_thickness_low.to_numpy()
    
    def _compute_scatter_map(self, views, low_h, low_w, scatter_kernels, kernel_depth, kernel_size):
        """计算下采样分辨率的散射图"""
        
        for view_idx in range(views):
            if view_idx % 50 == 0:
                print(f"  处理view {view_idx}/{views}")
            
            # 为当前view的每个像素计算散射
            for h in range(low_h):
                for w in range(low_w):
                    # 创建当前像素的非对称核
                    create_asymmetric_kernel_efficient(
                        self.water_thickness_low, scatter_kernels, self.asymmetric_kernel,
                        view_idx, h, w, self.asymmetry_coeff,
                        kernel_depth, kernel_size, low_h, low_w
                    )
                    
                    # 计算当前像素的散射值
                    compute_scatter_for_pixel(
                        self.projection_low, self.asymmetric_kernel, self.scatter_map_low,
                        view_idx, h, w, kernel_size, low_h, low_w
                    )

def run_efficient_scatter_correction(air_corrected_field, projection_field, scatter_kernels_field,
                                   mu_water=0.206, asymmetry_coeff=0.1, downsample_factor=16):
    """
    运行高效散射校正
    
    Args:
        air_corrected_field: 空气校正投影 ti.field (601, 1294, 952)
        projection_field: 原始投影 ti.field (601, 1294, 952)
        scatter_kernels_field: 散射核 ti.field (37, 159, 159)
        mu_water: 水的线性衰减系数
        asymmetry_coeff: 非对称性系数
        downsample_factor: 下采样因子
    
    Returns:
        corrected_projection: 散射校正后的投影 (numpy array)
        scatter_map: 散射估计图 (numpy array)
        water_thickness: 等效水厚图（下采样分辨率） (numpy array)
    """
    # 创建散射校正对象
    corrector = EfficientScatterCorrection(
        mu_water=mu_water,
        asymmetry_coeff=asymmetry_coeff,
        downsample_factor=downsample_factor
    )
    
    print("开始高效散射校正...")
    print(f"下采样因子: {downsample_factor}")
    print(f"μ水: {mu_water}")
    print(f"非对称性系数: {asymmetry_coeff}")
    
    # 执行散射校正
    corrected_projection, scatter_map, water_thickness = corrector.correct_scatter_efficient(
        air_corrected_field, projection_field, scatter_kernels_field
    )
    
    return corrected_projection, scatter_map, water_thickness

# 使用示例
if __name__ == "__main__":
    # 初始化Taichi
    ti.init(arch=ti.gpu, device_memory_fraction=0.9)
    
    # 创建ti.field格式的测试数据
    print("创建ti.field格式的测试数据...")
    
    views, orig_h, orig_w = 601, 1294, 952
    kernel_depth, kernel_size = 37, 159
    
    # 创建ti.field
    air_corrected_field = ti.field(dtype=ti.f32, shape=(views, orig_h, orig_w))
    projection_field = ti.field(dtype=ti.f32, shape=(views, orig_h, orig_w))
    scatter_kernels_field = ti.field(dtype=ti.f32, shape=(kernel_depth, kernel_size, kernel_size))
    
    # 填充测试数据
    air_corrected_np = np.random.rand(views, orig_h, orig_w).astype(np.float32) * 1000 + 500
    projection_np = np.random.rand(views, orig_h, orig_w).astype(np.float32) * 800 + 200
    scatter_kernels_np = np.random.rand(kernel_depth, kernel_size, kernel_size).astype(np.float32)
    
    # 归一化散射核
    for i in range(kernel_depth):
        scatter_kernels_np[i] = scatter_kernels_np[i] / np.sum(scatter_kernels_np[i])
    
    # 将数据复制到ti.field
    air_corrected_field.from_numpy(air_corrected_np)
    projection_field.from_numpy(projection_np)
    scatter_kernels_field.from_numpy(scatter_kernels_np)
    
    print(f"测试数据形状:")
    print(f"  air_corrected_field: {air_corrected_field.shape}")
    print(f"  projection_field: {projection_field.shape}")
    print(f"  scatter_kernels_field: {scatter_kernels_field.shape}")
    
    # 运行散射校正
    corrected_projection, scatter_map, water_thickness = run_efficient_scatter_correction(
        air_corrected_field, projection_field, scatter_kernels_field,
        mu_water=0.206,
        asymmetry_coeff=0.1,
        downsample_factor=16
    )
    
    print(f"\n结果形状:")
    print(f"  corrected_projection: {corrected_projection.shape}")
    print(f"  scatter_map: {scatter_map.shape}")
    print(f"  water_thickness: {water_thickness.shape}")
    
    # 保存结果（可选）
    # np.save("corrected_projection.npy", corrected_projection)
    # np.save("scatter_map.npy", scatter_map)
    # np.save("water_thickness.npy", water_thickness)