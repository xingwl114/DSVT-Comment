class BasicBlock(nn.Module):
    expansion: int = 1

    def __init__(
        self,
        inplanes: int,    # 输入通道数
        planes: int,      # 输出通道数
        stride: int = 1,  # 步长，用于控制是否下采样
        padding: int = 1, # 填充
        downsample: bool = False, # 是否开启残差分支的下采样
    ) -> None:
        super().__init__()
        # 第一层 3x3 卷积：如果 stride > 1，则在此处进行下采样（减小特征图尺寸）
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, eps=1e-3, momentum=0.01)
        self.relu1 = nn.ReLU()
        
        # 第二层 3x3 卷积：保持尺寸不变
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes, eps=1e-3, momentum=0.01)
        self.relu2 = nn.ReLU()
        
        self.downsample = downsample
        # 残差分支（Shortcut）：如果输入输出尺寸或通道不匹配，需要对 identity 进行变换
        if self.downsample:
            self.downsample_layer = nn.Sequential(
                # 使用 1x1 卷积调整通道数和尺寸
                nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(planes, eps=1e-3, momentum=0.01)
            )
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x # 保存原始输入用于残差连接

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # 如果需要下采样，则对 identity 分支进行处理
        if self.downsample:
            identity = self.downsample_layer(x)

        out += identity  # 残差相加：F(x) + x
        out = self.relu2(out) # 最后的激活

        return out

class BaseBEVResBackbone(nn.Module):
    def __init__(self, model_cfg, input_channels):
        super().__init__()
        self.model_cfg = model_cfg

        # 从配置中读取每一层级的 Block 数量、步长和卷积核数量
        if self.model_cfg.get('LAYER_NUMS', None) is not None:
            layer_nums = self.model_cfg.LAYER_NUMS      # 每个 Stage 中 Block 的数量
            layer_strides = self.model_cfg.LAYER_STRIDES # 每个 Stage 的下采样步长
            num_filters = self.model_cfg.NUM_FILTERS     # 每个 Stage 的通道数
        else:
            layer_nums = layer_strides = num_filters = []

        # 读取上采样（反卷积）相关的配置
        if self.model_cfg.get('UPSAMPLE_STRIDES', None) is not None:
            num_upsample_filters = self.model_cfg.NUM_UPSAMPLE_FILTERS # 反卷积后的通道数
            upsample_strides = self.model_cfg.UPSAMPLE_STRIDES         # 向上放大的倍数
        else:
            upsample_strides = num_upsample_filters = []

        num_levels = len(layer_nums) # 确定总共有多少个下采样层级（通常为 2-3 个）
        # 构建每一层输入的通道列表，起始为输入通道，后续为上一层输出通道
        c_in_list = [input_channels, *num_filters[:-1]]
        
        self.blocks = nn.ModuleList()   # 存储下采样卷积块
        self.deblocks = nn.ModuleList() # 存储上采样反卷积块
        
        for idx in range(num_levels):
            # 1. 构建下采样 Block：每个 Stage 的第一个 Block 负责改变尺寸和通道
            cur_layers = [
                BasicBlock(c_in_list[idx], num_filters[idx], layer_strides[idx], 1, True)
            ]
            # 2. 堆叠后续的残差块：保持尺寸和通道不变
            for k in range(layer_nums[idx]):
                cur_layers.extend([
                    BasicBlock(num_filters[idx], num_filters[idx])
                ])
            self.blocks.append(nn.Sequential(*cur_layers))
            
            # 3. 构建对应的上采样层级（如果有配置）
            if len(upsample_strides) > 0:
                stride = upsample_strides[idx]
                if stride >= 1:
                    # 使用 ConvTranspose2d（反卷积）进行特征图放大
                    self.deblocks.append(nn.Sequential(
                        nn.ConvTranspose2d(
                            num_filters[idx], num_upsample_filters[idx],
                            upsample_strides[idx],
                            stride=upsample_strides[idx], bias=False
                        ),
                        nn.BatchNorm2d(num_upsample_filters[idx], eps=1e-3, momentum=0.01),
                        nn.ReLU()
                    ))
                else:
                    # 如果 stride < 1，实际上是用普通卷积进行下采样压缩（较少见）
                    stride = np.round(1 / stride).astype(np.int)
                    self.deblocks.append(nn.Sequential(
                        nn.Conv2d(
                            num_filters[idx], num_upsample_filters[idx],
                            stride,
                            stride=stride, bias=False
                        ),
                        nn.BatchNorm2d(num_upsample_filters[idx], eps=1e-3, momentum=0.01),
                        nn.ReLU()
                    ))

        # 计算最后拼接（Concat）后的总通道数
        c_in = sum(num_upsample_filters) if len(num_upsample_filters) > 0 else sum(num_filters)
        
        # 特殊处理：如果上采样层比下采样层多，添加一个额外的反卷积层（用于细化特征）
        if len(upsample_strides) > num_levels:
            self.deblocks.append(nn.Sequential(
                nn.ConvTranspose2d(c_in, c_in, upsample_strides[-1], stride=upsample_strides[-1], bias=False),
                nn.BatchNorm2d(c_in, eps=1e-3, momentum=0.01),
                nn.ReLU(),
            ))

        self.num_bev_features = c_in # 最终输出给检测头的通道数

def forward(self, data_dict):
        # 从字典取出之前 Scatter 生成的 BEV 特征图 [B, C, H, W]
        spatial_features = data_dict['spatial_features']
        ups = [] # 用于存储每个层级上采样后的结果
        ret_dict = {}
        x = spatial_features
        
        # 逐层经过下采样 Blocks
        for i in range(len(self.blocks)):
            #特征提取与“下采样”（Downsampling）
            x = self.blocks[i](x)

            # 计算相对于原始输入的当前下采样倍率（如 1x, 2x, 4x）
            stride = int(spatial_features.shape[2] / x.shape[2])
            ret_dict['spatial_features_%dx' % stride] = x
            
            # 将当前层级的特征送入对应的上采样层（Deblock）
            # 分辨率恢复与“对齐”（Upsampling / Normalization）
            if len(self.deblocks) > 0:
                ups.append(self.deblocks[i](x))
            else:
                ups.append(x)

        # 将所有上采样到同一尺寸的特征图在通道维度拼接（Multi-scale Feature Fusion）
        if len(ups) > 1:
            x = torch.cat(ups, dim=1) # 融合不同层级的信息（深层语义+浅层细节）
        elif len(ups) == 1:
            x = ups[0]

        # 如果有额外的最后一层上采样，则执行
        if len(self.deblocks) > len(self.blocks):
            x = self.deblocks[-1](x)

        # 最终输出的 2D BEV 特征图，准备送入检测头（如 CenterHead）
        data_dict['spatial_features_2d'] = x

        return data_dict