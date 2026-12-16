"""Model UNeXt dan Rolling-UNet, loss, dan pelatihan.

UNeXt        : https://github.com/jeya-maria-jose/UNeXt-pytorch (MIT)
Rolling-UNet : https://github.com/Jiaoyang45/Rolling-Unet (MIT)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# pengganti timm
def to_2tuple(x):
    return tuple(x) if isinstance(x, (tuple, list)) else (x, x)


trunc_normal_ = nn.init.trunc_normal_


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep


class shiftmlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0., shift_size=5):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.dim = in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

        self.shift_size = shift_size
        self.pad = shift_size // 2

        
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()
    
# def shift(x, dim):

    def forward(self, x, H, W):
        # pdb.set_trace()
        B, N, C = x.shape

        xn = x.transpose(1, 2).view(B, C, H, W).contiguous()
        xn = F.pad(xn, (self.pad, self.pad, self.pad, self.pad) , "constant", 0)
        xs = torch.chunk(xn, self.shift_size, 1)
        x_shift = [torch.roll(x_c, shift, 2) for x_c, shift in zip(xs, range(-self.pad, self.pad+1))]
        x_cat = torch.cat(x_shift, 1)
        x_cat = torch.narrow(x_cat, 2, self.pad, H)
        x_s = torch.narrow(x_cat, 3, self.pad, W)


        x_s = x_s.reshape(B,C,H*W).contiguous()
        x_shift_r = x_s.transpose(1,2)


        x = self.fc1(x_shift_r)

        x = self.dwconv(x, H, W)
        x = self.act(x) 
        x = self.drop(x)

        xn = x.transpose(1, 2).view(B, C, H, W).contiguous()
        xn = F.pad(xn, (self.pad, self.pad, self.pad, self.pad) , "constant", 0)
        xs = torch.chunk(xn, self.shift_size, 1)
        x_shift = [torch.roll(x_c, shift, 3) for x_c, shift in zip(xs, range(-self.pad, self.pad+1))]
        x_cat = torch.cat(x_shift, 1)
        x_cat = torch.narrow(x_cat, 2, self.pad, H)
        x_s = torch.narrow(x_cat, 3, self.pad, W)
        x_s = x_s.reshape(B,C,H*W).contiguous()
        x_shift_c = x_s.transpose(1,2)

        x = self.fc2(x_shift_c)
        x = self.drop(x)
        return x


class shiftedBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, sr_ratio=1):
        super().__init__()


        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = shiftmlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):

        x = x + self.drop_path(self.mlp(self.norm2(x), H, W))
        return x


class DWConv(nn.Module):
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)

        return x

class OverlapPatchEmbed(nn.Module):
    """Image to Patch Embedding"""

    def __init__(self, img_size=224, patch_size=7, stride=4, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)

        self.img_size = img_size
        self.patch_size = patch_size
        self.H, self.W = img_size[0] // patch_size[0], img_size[1] // patch_size[1]
        self.num_patches = self.H * self.W
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=(patch_size[0] // 2, patch_size[1] // 2))
        self.norm = nn.LayerNorm(embed_dim)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)

        return x, H, W


class UNext(nn.Module):

    # Conv 3 + MLP 2 + shifted MLP
    
    def __init__(self,  num_classes, input_channels=3, deep_supervision=False,img_size=224, patch_size=16, in_chans=3,  embed_dims=[ 128, 160, 256],
                 num_heads=[1, 2, 4, 8], mlp_ratios=[4, 4, 4, 4], qkv_bias=False, qk_scale=None, drop_rate=0.,
                 attn_drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm,
                 depths=[1, 1, 1], sr_ratios=[8, 4, 2, 1], **kwargs):
        super().__init__()
        
        self.encoder1 = nn.Conv2d(3, 16, 3, stride=1, padding=1)  
        self.encoder2 = nn.Conv2d(16, 32, 3, stride=1, padding=1)  
        self.encoder3 = nn.Conv2d(32, 128, 3, stride=1, padding=1)

        self.ebn1 = nn.BatchNorm2d(16)
        self.ebn2 = nn.BatchNorm2d(32)
        self.ebn3 = nn.BatchNorm2d(128)
        
        self.norm3 = norm_layer(embed_dims[1])
        self.norm4 = norm_layer(embed_dims[2])

        self.dnorm3 = norm_layer(160)
        self.dnorm4 = norm_layer(128)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.block1 = nn.ModuleList([shiftedBlock(
            dim=embed_dims[1], num_heads=num_heads[0], mlp_ratio=1, qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[0], norm_layer=norm_layer,
            sr_ratio=sr_ratios[0])])

        self.block2 = nn.ModuleList([shiftedBlock(
            dim=embed_dims[2], num_heads=num_heads[0], mlp_ratio=1, qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[1], norm_layer=norm_layer,
            sr_ratio=sr_ratios[0])])

        self.dblock1 = nn.ModuleList([shiftedBlock(
            dim=embed_dims[1], num_heads=num_heads[0], mlp_ratio=1, qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[0], norm_layer=norm_layer,
            sr_ratio=sr_ratios[0])])

        self.dblock2 = nn.ModuleList([shiftedBlock(
            dim=embed_dims[0], num_heads=num_heads[0], mlp_ratio=1, qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[1], norm_layer=norm_layer,
            sr_ratio=sr_ratios[0])])

        self.patch_embed3 = OverlapPatchEmbed(img_size=img_size // 4, patch_size=3, stride=2, in_chans=embed_dims[0],
                                              embed_dim=embed_dims[1])
        self.patch_embed4 = OverlapPatchEmbed(img_size=img_size // 8, patch_size=3, stride=2, in_chans=embed_dims[1],
                                              embed_dim=embed_dims[2])

        self.decoder1 = nn.Conv2d(256, 160, 3, stride=1,padding=1)  
        self.decoder2 =   nn.Conv2d(160, 128, 3, stride=1, padding=1)  
        self.decoder3 =   nn.Conv2d(128, 32, 3, stride=1, padding=1) 
        self.decoder4 =   nn.Conv2d(32, 16, 3, stride=1, padding=1)
        self.decoder5 =   nn.Conv2d(16, 16, 3, stride=1, padding=1)

        self.dbn1 = nn.BatchNorm2d(160)
        self.dbn2 = nn.BatchNorm2d(128)
        self.dbn3 = nn.BatchNorm2d(32)
        self.dbn4 = nn.BatchNorm2d(16)
        
        self.final = nn.Conv2d(16, num_classes, kernel_size=1)

        self.soft = nn.Softmax(dim =1)

    def forward(self, x):
        
        B = x.shape[0]
        # Encoder

        # Stage 1
        out = F.relu(F.max_pool2d(self.ebn1(self.encoder1(x)),2,2))
        t1 = out
        # Stage 2
        out = F.relu(F.max_pool2d(self.ebn2(self.encoder2(out)),2,2))
        t2 = out
        # Stage 3
        out = F.relu(F.max_pool2d(self.ebn3(self.encoder3(out)),2,2))
        t3 = out

        # Tokenized MLP Stage

        out,H,W = self.patch_embed3(out)
        for i, blk in enumerate(self.block1):
            out = blk(out, H, W)
        out = self.norm3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        t4 = out

        # Bottleneck

        out ,H,W= self.patch_embed4(out)
        for i, blk in enumerate(self.block2):
            out = blk(out, H, W)
        out = self.norm4(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        # Stage 4

        out = F.relu(F.interpolate(self.dbn1(self.decoder1(out)),scale_factor=(2,2),mode ='bilinear'))
        
        out = torch.add(out,t4)
        _,_,H,W = out.shape
        out = out.flatten(2).transpose(1,2)
        for i, blk in enumerate(self.dblock1):
            out = blk(out, H, W)

        # Stage 3
        
        out = self.dnorm3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        out = F.relu(F.interpolate(self.dbn2(self.decoder2(out)),scale_factor=(2,2),mode ='bilinear'))
        out = torch.add(out,t3)
        _,_,H,W = out.shape
        out = out.flatten(2).transpose(1,2)
        
        for i, blk in enumerate(self.dblock2):
            out = blk(out, H, W)

        out = self.dnorm4(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        out = F.relu(F.interpolate(self.dbn3(self.decoder3(out)),scale_factor=(2,2),mode ='bilinear'))
        out = torch.add(out,t2)
        out = F.relu(F.interpolate(self.dbn4(self.decoder4(out)),scale_factor=(2,2),mode ='bilinear'))
        out = torch.add(out,t1)
        out = F.relu(F.interpolate(self.decoder5(out),scale_factor=(2,2),mode ='bilinear'))

        return self.final(out)


class Lo2(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0., shift_size=5):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.dim = in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.fc2 = nn.Linear(in_features, hidden_features)
        self.fc3 = nn.Linear(in_features, hidden_features)
        self.fc4 = nn.Linear(in_features, hidden_features)
        self.fc5 = nn.Linear(in_features * 2, hidden_features)
        self.fc6 = nn.Linear(hidden_features * 2, out_features)
        self.drop = nn.Dropout(drop)
        self.dwconv = RDWConv(hidden_features)
        self.act1 = act_layer()
        self.act2 = nn.ReLU()
        self.norm1 = nn.LayerNorm(hidden_features * 2)
        self.norm2 = nn.BatchNorm2d(hidden_features)
        self.shift_size = shift_size
        self.pad = shift_size // 2
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        B, N, C = x.shape

        # DOR-MLP
        xn = x.transpose(1, 2).view(B, C, H, W).contiguous()
        xs = torch.chunk(xn, C, 1)
        x_shift = [torch.roll(x_c, shift, 2) for x_c, shift in zip(xs, range(0, C))]
        x_cat = torch.cat(x_shift, 1)
        x_s = x_cat.reshape(B, C, H * W).contiguous()
        x_shift_r = x_s.transpose(1, 2)
        x_shift_r = self.fc1(x_shift_r)
        x_shift_r = self.act1(x_shift_r)
        x_shift_r = self.drop(x_shift_r)
        xn = x_shift_r.transpose(1, 2).view(B, C, H, W).contiguous()
        xs = torch.chunk(xn, C, 1)
        x_shift = [torch.roll(x_c, shift, 3) for x_c, shift in zip(xs, range(0, C))]
        x_cat = torch.cat(x_shift, 1)
        x_s = x_cat.reshape(B, C, H * W).contiguous()
        x_shift_c = x_s.transpose(1, 2)
        x_shift_c = self.fc2(x_shift_c)
        x_1 = self.drop(x_shift_c)

           # OR-MLP
        xn = x.transpose(1, 2).view(B, C, H, W).contiguous()
        xs = torch.chunk(xn, C, 1)
        x_shift = [torch.roll(x_c, -shift, 3) for x_c, shift in zip(xs, range(0, C))]
        x_cat = torch.cat(x_shift, 1)
        x_s = x_cat.reshape(B, C, H * W).contiguous()
        x_shift_c = x_s.transpose(1, 2)
        x_shift_c = self.fc3(x_shift_c)
        x_shift_c = self.act1(x_shift_c)
        x_shift_c = self.drop(x_shift_c)
        xn = x_shift_c.transpose(1, 2).view(B, C, H, W).contiguous()
        xs = torch.chunk(xn, C, 1)
        x_shift = [torch.roll(x_c, shift, 2) for x_c, shift in zip(xs, range(0, C))]
        x_cat = torch.cat(x_shift, 1)
        x_s = x_cat.reshape(B, C, H * W).contiguous()
        x_shift_r = x_s.transpose(1, 2)
        x_shift_r = self.fc4(x_shift_r)
        x_2 = self.drop(x_shift_r)

        x_1 = torch.add(x_1, x)
        x_2 = torch.add(x_2, x)
        x1 = torch.cat([x_1, x_2], dim=2)
        x1 = self.norm1(x1)
        x1 = self.fc5(x1)
        x1 = self.drop(x1)
        x1 = torch.add(x1, x)
        x2 = x.transpose(1, 2).view(B, C, H, W)

        x2 = self.dwconv(x2, H, W)
        x2 = self.act2(x2)
        x2 = self.norm2(x2)
        x2 = x2.flatten(2).transpose(1, 2)

        x3 = torch.cat([x1, x2], dim=2)
        x3 = self.fc6(x3)
        x3 = self.drop(x3)
        return x3


class Lo2Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, sr_ratio=1):
        super().__init__()

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Lo2(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        x = self.drop_path(self.mlp(x, H, W))
        return x


class RDWConv(nn.Module):
    def __init__(self, dim=768):
        super(RDWConv, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)
        self.point_conv = nn.Conv2d(dim, dim, 1, 1, 0, bias=True, groups=1)

    def forward(self, x, H, W):
        x = self.dwconv(x)
        x = self.point_conv(x)
        return x


class Feature_Incentive_Block(nn.Module):
    def __init__(self, img_size=224, patch_size=7, stride=4, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)

        self.img_size = img_size
        self.patch_size = patch_size
        self.H, self.W = img_size[0] // patch_size[0], img_size[1] // patch_size[1]
        self.num_patches = self.H * self.W
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=(patch_size[0] // 2, patch_size[1] // 2))
        self.norm = nn.LayerNorm(embed_dim)
        self.act = nn.GELU()
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.act(x)
        x = self.norm(x)
        return x, H, W


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, input):
        return self.conv(input)


class D_DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(D_DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, input):
        return self.conv(input)


class Rolling_Unet_S(nn.Module):
    def __init__(self, num_classes, input_channels=3, deep_supervision=False, img_size=224,
                 embed_dims=[16, 32, 64, 128, 256],
                 num_heads=[1, 2, 4, 8], qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm, depths=[1, 1, 1], sr_ratios=[8, 4, 2, 1], **kwargs):
        super().__init__()

        self.conv1 = DoubleConv(input_channels, embed_dims[0])
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = DoubleConv(embed_dims[0], embed_dims[1])
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = DoubleConv(embed_dims[1], embed_dims[2])
        self.pool3 = nn.MaxPool2d(2)

        self.pool4 = nn.MaxPool2d(2)

        self.FIBlock1 = Feature_Incentive_Block(img_size=img_size // 4, patch_size=3, stride=1,
                                                    in_chans=embed_dims[2],
                                                    embed_dim=embed_dims[3])
        self.FIBlock2 = Feature_Incentive_Block(img_size=img_size // 8, patch_size=3, stride=1,
                                                    in_chans=embed_dims[3],
                                                    embed_dim=embed_dims[4])
        self.FIBlock3 = Feature_Incentive_Block(img_size=img_size // 8, patch_size=3, stride=1,
                                                    in_chans=embed_dims[4],
                                                    embed_dim=embed_dims[3])

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.block1 = nn.ModuleList([Lo2Block(
            dim=embed_dims[3], num_heads=num_heads[0], mlp_ratio=1, qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[0], norm_layer=norm_layer,
            sr_ratio=sr_ratios[0])])
        self.block2 = nn.ModuleList([Lo2Block(
            dim=embed_dims[4], num_heads=num_heads[0], mlp_ratio=1, qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate + 0.1, attn_drop=attn_drop_rate, drop_path=dpr[1], norm_layer=norm_layer,
            sr_ratio=sr_ratios[0])])
        self.block3 = nn.ModuleList([Lo2Block(
            dim=embed_dims[3], num_heads=num_heads[0], mlp_ratio=1, qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[0], norm_layer=norm_layer,
            sr_ratio=sr_ratios[0])])

        self.norm1 = norm_layer(embed_dims[3])
        self.norm2 = norm_layer(embed_dims[4])
        self.norm3 = norm_layer(embed_dims[3])

        self.FIBlock4 = nn.Conv2d(embed_dims[3], embed_dims[2], 3, stride=1, padding=1)
        self.dbn4 = nn.BatchNorm2d(embed_dims[2])

        self.decoder3 = D_DoubleConv(embed_dims[2], embed_dims[1])
        self.decoder2 = D_DoubleConv(embed_dims[1], embed_dims[0])
        self.decoder1 = D_DoubleConv(embed_dims[0], 8)

        self.final = nn.Conv2d(8, num_classes, kernel_size=1)

    def forward(self, x):
        B = x.shape[0]

        # Conv Stage
        out = self.conv1(x)
        t1 = out
        out = self.pool1(out)
        out = self.conv2(out)
        t2 = out
        out = self.pool2(out)
        out = self.conv3(out)
        t3 = out
        out = self.pool3(out)

        # Stage 4
        out, H, W = self.FIBlock1(out)
        for i, blk in enumerate(self.block1):
            out = blk(out, H, W)
        out = self.norm1(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        t4 = out
        out = self.pool4(out)

        # Bottleneck
        out, H, W = self.FIBlock2(out)
        for i, blk in enumerate(self.block2):
            out = blk(out, H, W)
        out = self.norm2(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        out, H, W = self.FIBlock3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        out = F.interpolate(out, scale_factor=(2, 2), mode='bilinear')

        # Stage 4
        out = torch.add(out, t4)
        out = out.flatten(2).transpose(1, 2)
        for i, blk in enumerate(self.block3):
            out = blk(out, H * 2, W * 2)
        out = self.norm3(out)
        out = out.reshape(B, H * 2, W * 2, -1).permute(0, 3, 1, 2).contiguous()
        out = F.interpolate(F.relu(self.dbn4(self.FIBlock4(out))), scale_factor=(2, 2), mode='bilinear')

        # Conv Stage
        out = torch.add(out, t3)
        out = F.interpolate(self.decoder3(out), scale_factor=(2, 2), mode='bilinear')
        out = torch.add(out, t2)
        out = F.interpolate(self.decoder2(out), scale_factor=(2, 2), mode='bilinear')
        out = torch.add(out, t1)
        out = self.decoder1(out)

        out = self.final(out)

        return out


class Rolling_Unet_M(nn.Module):
    def __init__(self, num_classes, input_channels=3, deep_supervision=False, img_size=224,
                 embed_dims=[32, 64, 128, 256, 512],
                 num_heads=[1, 2, 4, 8], qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm, depths=[1, 1, 1], sr_ratios=[8, 4, 2, 1], **kwargs):
        super().__init__()

        self.conv1 = DoubleConv(input_channels, embed_dims[0])
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = DoubleConv(embed_dims[0], embed_dims[1])
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = DoubleConv(embed_dims[1], embed_dims[2])
        self.pool3 = nn.MaxPool2d(2)

        self.pool4 = nn.MaxPool2d(2)

        self.FIBlock1 = Feature_Incentive_Block(img_size=img_size // 4, patch_size=3, stride=1,
                                                    in_chans=embed_dims[2],
                                                    embed_dim=embed_dims[3])
        self.FIBlock2 = Feature_Incentive_Block(img_size=img_size // 8, patch_size=3, stride=1,
                                                    in_chans=embed_dims[3],
                                                    embed_dim=embed_dims[4])
        self.FIBlock3 = Feature_Incentive_Block(img_size=img_size // 8, patch_size=3, stride=1,
                                                    in_chans=embed_dims[4],
                                                    embed_dim=embed_dims[3])

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.block1 = nn.ModuleList([Lo2Block(
            dim=embed_dims[3], num_heads=num_heads[0], mlp_ratio=1, qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[0], norm_layer=norm_layer,
            sr_ratio=sr_ratios[0])])
        self.block2 = nn.ModuleList([Lo2Block(
            dim=embed_dims[4], num_heads=num_heads[0], mlp_ratio=1, qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate + 0.2, attn_drop=attn_drop_rate, drop_path=dpr[1], norm_layer=norm_layer,
            sr_ratio=sr_ratios[0])])
        self.block3 = nn.ModuleList([Lo2Block(
            dim=embed_dims[3], num_heads=num_heads[0], mlp_ratio=1, qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[0], norm_layer=norm_layer,
            sr_ratio=sr_ratios[0])])

        self.norm1 = norm_layer(embed_dims[3])
        self.norm2 = norm_layer(embed_dims[4])
        self.norm3 = norm_layer(embed_dims[3])

        self.FIBlock4 = nn.Conv2d(embed_dims[3], embed_dims[2], 3, stride=1, padding=1)
        self.dbn4 = nn.BatchNorm2d(embed_dims[2])

        self.decoder3 = D_DoubleConv(embed_dims[2], embed_dims[1])
        self.decoder2 = D_DoubleConv(embed_dims[1], embed_dims[0])
        self.decoder1 = D_DoubleConv(embed_dims[0], 16)

        self.final = nn.Conv2d(16, num_classes, kernel_size=1)

    def forward(self, x):
        B = x.shape[0]

        # Conv Stage
        out = self.conv1(x)
        t1 = out
        out = self.pool1(out)
        out = self.conv2(out)
        t2 = out
        out = self.pool2(out)
        out = self.conv3(out)
        t3 = out
        out = self.pool3(out)

        # Stage 4
        out, H, W = self.FIBlock1(out)
        for i, blk in enumerate(self.block1):
            out = blk(out, H, W)
        out = self.norm1(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        t4 = out
        out = self.pool4(out)

        # Bottleneck
        out, H, W = self.FIBlock2(out)
        for i, blk in enumerate(self.block2):
            out = blk(out, H, W)
        out = self.norm2(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        out, H, W = self.FIBlock3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        out = F.interpolate(out, scale_factor=(2, 2), mode='bilinear')

        # Stage 4
        out = torch.add(out, t4)
        out = out.flatten(2).transpose(1, 2)
        for i, blk in enumerate(self.block3):
            out = blk(out, H * 2, W * 2)
        out = self.norm3(out)
        out = out.reshape(B, H * 2, W * 2, -1).permute(0, 3, 1, 2).contiguous()
        out = F.interpolate(F.relu(self.dbn4(self.FIBlock4(out))), scale_factor=(2, 2), mode='bilinear')

        # Conv Stage
        out = torch.add(out, t3)
        out = F.interpolate(self.decoder3(out), scale_factor=(2, 2), mode='bilinear')
        out = torch.add(out, t2)
        out = F.interpolate(self.decoder2(out), scale_factor=(2, 2), mode='bilinear')
        out = torch.add(out, t1)
        out = self.decoder1(out)

        out = self.final(out)

        return out


import os, time, json, random
import numpy as np
import pandas as pd
from usg_np import per_image_metrics, summarize

IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


# Lo2 versi vektor
def _roll_ch(x, dim, sign):
    B, C, H, W = x.shape
    n = x.shape[dim]
    c = torch.arange(C, device=x.device).view(C, 1)
    p = torch.arange(n, device=x.device).view(1, n)
    idx = (p - sign * c) % n
    if dim == 2:
        idx = idx.view(1, C, n, 1).expand(B, C, n, W)
    else:
        idx = idx.view(1, C, 1, n).expand(B, C, H, n)
    return torch.gather(x, dim, idx)


class Lo2Fast(Lo2):
    def forward(self, x, H, W):
        B, N, C = x.shape
        xn = x.transpose(1, 2).reshape(B, C, H, W)
        # OR-MLP #1: geser tinggi(+c) -> fc1 -> geser lebar(+c) -> fc2
        t = _roll_ch(xn, 2, +1).reshape(B, C, H * W).transpose(1, 2)
        t = self.drop(self.act1(self.fc1(t)))
        t = t.transpose(1, 2).reshape(B, C, H, W)
        t = _roll_ch(t, 3, +1).reshape(B, C, H * W).transpose(1, 2)
        x_1 = self.drop(self.fc2(t))
        # OR-MLP #2: geser lebar(-c) -> fc3 -> geser tinggi(+c) -> fc4
        t = _roll_ch(xn, 3, -1).reshape(B, C, H * W).transpose(1, 2)
        t = self.drop(self.act1(self.fc3(t)))
        t = t.transpose(1, 2).reshape(B, C, H, W)
        t = _roll_ch(t, 2, +1).reshape(B, C, H * W).transpose(1, 2)
        x_2 = self.drop(self.fc4(t))
        x_1 = x_1 + x
        x_2 = x_2 + x
        x1 = torch.cat([x_1, x_2], dim=2)
        x1 = self.norm1(x1)
        x1 = self.fc5(x1)
        x1 = self.drop(x1)
        x1 = x1 + x
        x2 = self.dwconv(xn, H, W)
        x2 = self.act2(x2)
        x2 = self.norm2(x2)
        x2 = x2.flatten(2).transpose(1, 2)
        x3 = torch.cat([x1, x2], dim=2)
        x3 = self.fc6(x3)
        return self.drop(x3)


def check_fast_equivalence(dim=16, H=6, W=8):
    """Bandingkan Lo2 resmi vs Lo2Fast (harus identik). Mengembalikan galat maksimum."""
    torch.manual_seed(0)
    m = Lo2(dim, hidden_features=dim).eval()
    f = Lo2Fast(dim, hidden_features=dim).eval()
    f.load_state_dict(m.state_dict())
    x = torch.randn(2, H * W, dim)
    with torch.no_grad():
        return (m(x, H, W) - f(x, H, W)).abs().max().item()


MODEL_FACTORY = {
    "unext":      lambda: UNext(num_classes=1, input_channels=3, img_size=256),
    "rolling_s":  lambda: Rolling_Unet_S(num_classes=1, input_channels=3, img_size=256),
    "rolling_m":  lambda: Rolling_Unet_M(num_classes=1, input_channels=3, img_size=256),
}
PRETTY = {"unext": "UNeXt", "rolling_s": "Rolling-UNet-S", "rolling_m": "Rolling-UNet-M"}


def build_model(name, fast_roll=True):
    m = MODEL_FACTORY[name]()
    if fast_roll:
        for mod in m.modules():
            if type(mod) is Lo2:
                mod.__class__ = Lo2Fast
    return m


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


# loss resmi: 0.5*BCE + Dice
class BCEDiceLoss(nn.Module):
    def forward(self, logits, target):
        logits = logits.float()
        bce = F.binary_cross_entropy_with_logits(logits, target)
        smooth = 1e-5
        p = torch.sigmoid(logits)
        num = target.size(0)
        p = p.reshape(num, -1)
        t = target.reshape(num, -1)
        inter = (p * t).sum(1)
        dice = (2. * inter + smooth) / (p.sum(1) + t.sum(1) + smooth)
        dice = 1 - dice.sum() / num
        return 0.5 * bce + dice


# data di GPU
def to_gpu(imgs, masks, device):
    X = torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous().to(device)
    Y = torch.from_numpy(masks).unsqueeze(1).contiguous().to(device)
    return X, Y


def prep(xb):
    """uint8 (B,3,H,W)"""
    mean = torch.tensor(IMNET_MEAN, device=xb.device).view(1, 3, 1, 1)
    std = torch.tensor(IMNET_STD, device=xb.device).view(1, 3, 1, 1)
    return (xb.float() / 255. - mean) / std


def augment(x, y):
    """RandomRotate90(p=.5) + Flip(p=.5) per sampel, seperti pipeline resmi."""
    xs, ys = [], []
    for i in range(x.shape[0]):
        xi, yi = x[i], y[i]
        if random.random() < 0.5:
            k = random.randint(0, 3)
            xi = torch.rot90(xi, k, (1, 2)); yi = torch.rot90(yi, k, (1, 2))
        if random.random() < 0.5:
            d = random.choice([(1,), (2,), (1, 2)])
            xi = torch.flip(xi, d); yi = torch.flip(yi, d)
        xs.append(xi); ys.append(yi)
    return torch.stack(xs), torch.stack(ys)


def _autocast(device, amp):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=bool(amp and device.type == "cuda"))


def _scaler(device, amp):
    en = bool(amp and device.type == "cuda")
    try:
        return torch.amp.GradScaler("cuda", enabled=en)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=en)


@torch.no_grad()
def eval_fast(model, X, Y, criterion, device, bs=8, amp=True):
    """Evaluasi cepat di GPU per epoch. Mengembalikan loss, Dice/IoU rerata per-citra,"""
    model.eval()
    N = X.shape[0]
    inter_l, p_l, g_l, loss_sum = [], [], [], 0.0
    for i in range(0, N, bs):
        xb, yb = prep(X[i:i + bs]), Y[i:i + bs].float()
        with _autocast(device, amp):
            out = model(xb)
        loss_sum += criterion(out, yb).item() * xb.shape[0]
        pred = torch.sigmoid(out.float()) > 0.5
        gt = yb > 0.5
        inter_l.append((pred & gt).flatten(1).sum(1).float())
        p_l.append(pred.flatten(1).sum(1).float())
        g_l.append(gt.flatten(1).sum(1).float())
    inter, ps, gs = torch.cat(inter_l), torch.cat(p_l), torch.cat(g_l)
    eps = 1e-5
    dice_img = ((2 * inter + eps) / (ps + gs + eps)).mean().item()
    iou_img = ((inter + eps) / (ps + gs - inter + eps)).mean().item()
    pi, pd_ = 0.0, 0.0
    for i in range(0, N, bs):
        I = inter[i:i + bs].sum(); U = (ps[i:i + bs] + gs[i:i + bs] - inter[i:i + bs]).sum()
        iou_b = ((I + eps) / (U + eps)).item()
        n_b = min(bs, N - i)
        pi += iou_b * n_b
        pd_ += (2 * iou_b / (iou_b + 1)) * n_b
    return dict(loss=loss_sum / N, dice=dice_img, iou=iou_img, paper_iou=pi / N, paper_dice=pd_ / N)


@torch.no_grad()
def predict_binary(model, imgs_np, device, bs=32, amp=True):
    """imgs_np (N,H,W,3) uint8 -> prediksi biner (N,H,W) uint8 (numpy)."""
    model.eval()
    out = []
    for i in range(0, len(imgs_np), bs):
        xb = torch.from_numpy(imgs_np[i:i + bs]).permute(0, 3, 1, 2).contiguous().to(device)
        with _autocast(device, amp):
            lo = model(prep(xb))
        out.append((torch.sigmoid(lo.float()) > 0.5).squeeze(1).cpu().numpy().astype(np.uint8))
    return np.concatenate(out)


def evaluate_full(model, imgs_np, masks_np, device, bs=32, amp=True, with_hd95=True):
    """Metrik lengkap per citra (Dice, IoU, HD95 dalam piksel pada resolusi 256x256)."""
    pred = predict_binary(model, imgs_np, device, bs, amp)
    return per_image_metrics(pred, masks_np, with_hd95=with_hd95), pred


# benchmark kecepatan & perencanaan epoch
def bench_iter_time(model_name, device, bs=8, n_warm=5, n=20, amp=True):
    model = build_model(model_name).to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    crit, scaler = BCEDiceLoss(), _scaler(device, amp)
    x = torch.randn(bs, 3, 256, 256, device=device)
    y = (torch.rand(bs, 1, 256, 256, device=device) > 0.7).float()
    def step():
        opt.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            out = model(x)
        loss = crit(out, y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    for _ in range(n_warm): step()
    if device.type == "cuda": torch.cuda.synchronize()
    t = time.time()
    for _ in range(n): step()
    if device.type == "cuda": torch.cuda.synchronize()
    return (time.time() - t) / n


def plan_epochs(model_names, n_train, n_val, n_runs, budget_s, device, max_epochs=400, bs=8, amp=True):
    """Pilih jumlah epoch (<=400) agar total waktu latih muat dalam budget_s."""
    rows, per_epoch_total = [], 0.0
    for m in model_names:
        it = bench_iter_time(m, device, bs=bs, amp=amp)
        if device.type == "cuda": torch.cuda.empty_cache()
        ep = (n_train // bs) * it + (n_val / bs) * it * 0.35 + 0.05
        rows.append(dict(model=m, detik_per_iterasi=round(it, 4), detik_per_epoch=round(ep, 2),
                         menit_per_400_epoch=round(ep * 400 / 60, 1)))
        per_epoch_total += ep * n_runs
    epochs = int(min(max_epochs, max_epochs * budget_s / (per_epoch_total * max_epochs)))
    epochs = max(30, (epochs // 10) * 10)
    est_h = per_epoch_total * epochs / 3600
    return epochs, pd.DataFrame(rows), est_h


# satu run pelatihan lengkap
def run_one(scenario, model_name, split_seed, tr, va, te, epochs, outdir, device,
            select="paper_iou", amp=True, train_seed=1029, bs=8, lr=1e-4, wd=1e-4,
            save_ckpt=True, log_every=25, extra_info=None):
    """tr / va / te : tuple (imgs_np, masks_np)  (te boleh None)"""
    tag = f"{scenario}_{model_name}_s{split_seed}"
    os.makedirs(os.path.join(outdir, "results"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "ckpt"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "perimage"), exist_ok=True)
    res_path = os.path.join(outdir, "results", tag + ".json")
    if os.path.exists(res_path):
        print(f"[skip] {tag} sudah ada"); return json.load(open(res_path))

    seed_all(train_seed)
    Xtr, Ytr = to_gpu(*tr, device)
    Xva, Yva = to_gpu(*va, device)
    model = build_model(model_name).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit, scaler = BCEDiceLoss(), _scaler(device, amp)

    N = Xtr.shape[0]
    n_it = N // bs
    hist, best, best_state = [], None, None
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=device)
        loss_acc = torch.zeros((), device=device)
        for it in range(n_it):
            idx = perm[it * bs:(it + 1) * bs]
            xb, yb = augment(prep(Xtr[idx]), Ytr[idx].float())
            opt.zero_grad(set_to_none=True)
            with _autocast(device, amp):
                out = model(xb)
            loss = crit(out, yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            loss_acc += loss.detach()
        sched.step()
        v = eval_fast(model, Xva, Yva, crit, device, amp=amp)
        rec = dict(epoch=ep, train_loss=(loss_acc / n_it).item(), **{f"val_{k}": val for k, val in v.items()})
        hist.append(rec)
        if not np.isfinite(rec["train_loss"]):
            if amp and device.type == "cuda":
                print(f"[{tag}] loss NaN dengan AMP -> run diulang tanpa AMP (fp32)")
                del model, opt, Xtr, Ytr, Xva, Yva
                torch.cuda.empty_cache()
                return run_one(scenario, model_name, split_seed, tr, va, te, epochs, outdir, device,
                               select, False, train_seed, bs, lr, wd, save_ckpt, log_every, extra_info)
            raise RuntimeError(f"[{tag}] loss NaN pada epoch {ep}")
        if best is None or v[select] > best[select]:
            best = dict(v, epoch=ep)
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        if ep % log_every == 0 or ep == epochs - 1:
            print(f"[{tag}] ep {ep + 1:>3}/{epochs} loss {rec['train_loss']:.4f} | val dice {v['dice']:.4f} "
                  f"iou {v['iou']:.4f} paperIoU {v['paper_iou']:.4f} | best({select}) {best[select]:.4f}@{best['epoch'] + 1} "
                  f"| {(time.time() - t0) / 60:.1f} mnt")
    train_sec = time.time() - t0
    last_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    last_val = hist[-1]

    out = dict(tag=tag, scenario=scenario, model=model_name, split_seed=split_seed, epochs=epochs,
               select=select, n_train=int(N), n_val=int(Xva.shape[0]), params=count_params(model),
               train_seconds=train_sec, amp=bool(amp), best_epoch=best["epoch"] + 1, best_val=best,
               last_val={k.replace("val_", ""): v for k, v in last_val.items() if k.startswith("val_")},
               history=hist, extra=extra_info or {})
    if save_ckpt:
        torch.save(best_state, os.path.join(outdir, "ckpt", f"{tag}_best.pt"))
    ev = te if te is not None else va
    for which, st in (("best", best_state), ("last", last_state)):
        model.load_state_dict(st)
        df, _ = evaluate_full(model, ev[0], ev[1], device, amp=amp)
        out[f"eval_{which}"] = summarize(df)
        out[f"eval_{which}_std"] = {k: float(df[k].std()) for k in ("dice", "iou", "hd95")}
        df.to_csv(os.path.join(outdir, "perimage", f"{tag}_{which}.csv"), index=False)
    out["eval_on"] = "test" if te is not None else "val(=test, protokol paper)"
    json.dump(out, open(res_path, "w"))
    print(f"[selesai] {tag}: {train_sec / 60:.1f} mnt | eval_best dice {out['eval_best']['dice']:.4f} "
          f"iou {out['eval_best']['iou']:.4f} hd95 {out['eval_best']['hd95']:.2f}")
    del model, opt, Xtr, Ytr, Xva, Yva
    if device.type == "cuda": torch.cuda.empty_cache()
    return out


# efisiensi
def gmacs(model, size=256):
    """GMACs (=FLOPs/2) lewat torch.utils.flop_counter"""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        model = model.eval().cpu()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(torch.randn(1, 3, size, size))
        return fc.get_total_flops() / 2 / 1e9
    except Exception as e:
        print("FLOPs gagal dihitung:", e); return float("nan")


@torch.no_grad()
def latency_ms(model, device, size=256, n=30, warm=5, bs=1):
    model = model.eval().to(device)
    x = torch.randn(bs, 3, size, size, device=device)
    for _ in range(warm): model(x)
    if device.type == "cuda": torch.cuda.synchronize()
    t = time.time()
    for _ in range(n): model(x)
    if device.type == "cuda": torch.cuda.synchronize()
    return (time.time() - t) / n * 1000
