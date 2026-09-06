"""
Heatmap Generation Module

This module contains functions for generating attention heatmaps using
Grad-Eclip, Grad-CAM, and other methods.

模块功能：
- sim_qk: 计算查询（class token）和键（patch tokens）之间的相似度
- grad_eclip: 生成Grad-Eclip热力图
- grad_cam: 生成Grad-CAM热力图
- self_attn: 从注意力权重生成自注意力热力图

使用示例：
    from src.heatmap import grad_eclip, grad_cam
    from src.clip_encoder import clip_encode_dense
    
    # 获取中间特征
    outputs, x_in, vs, qs, ks, attns, atten_outs, map_size = clip_encode_dense(
        image, model, n=1
    )
    
    # 计算图像和文本的相似度
    cosine_sim = (img_embedding @ text_features.T)[0]
    
    # 生成Grad-Eclip热力图
    heatmap = grad_eclip(cosine_sim[0], qs, ks, vs, atten_outs, map_size)
    # heatmap形状: [14, 14] 或 [feah, feaw]
"""

import torch
import torch.nn.functional as F


def sim_qk(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """
    计算查询（class token）和键（patch tokens）之间的归一化余弦相似度。
    
    该函数提取class token的查询向量和所有patch token的键向量，计算它们之间的
    余弦相似度，并进行归一化到[0, 1]范围。
    
    输入参数：
        q (torch.Tensor): 查询张量，形状为 [seq_len, batch, embed_dim]
            示例: torch.randn(197, 1, 512)  # 197个token（1个class + 196个patch）
            说明: seq_len通常为197（ViT-B/32），包括1个class token和196个patch token
        
        k (torch.Tensor): 键张量，形状为 [seq_len, batch, embed_dim]
            示例: torch.randn(197, 1, 512)
            说明: 必须与q的形状相同
    
    输出结果：
        cosine_qk (torch.Tensor): 归一化的余弦相似度，形状为 [num_patches]
            示例: torch.Tensor([196])  # 196个patch token的相似度值
            说明: 值范围在[0, 1]之间，表示每个patch与class token的相似程度
    
    使用示例：
        >>> q = torch.randn(197, 1, 512)
        >>> k = torch.randn(197, 1, 512)
        >>> similarity = sim_qk(q, k)
        >>> print(similarity.shape)  # torch.Size([196])
        >>> print(similarity.min(), similarity.max())  # tensor(0.) tensor(1.)
    """
    q_cls = F.normalize(q[:1, 0, :], dim=-1)
    k_patch = F.normalize(k[1:, 0, :], dim=-1)
    
    cosine_qk = (q_cls * k_patch).sum(-1)
    cosine_qk_max = cosine_qk.max(dim=-1, keepdim=True)[0]
    cosine_qk_min = cosine_qk.min(dim=-1, keepdim=True)[0]
    cosine_qk = (cosine_qk - cosine_qk_min) / (cosine_qk_max - cosine_qk_min)
    
    return cosine_qk


def grad_eclip(c: torch.Tensor,
              qs: list,
              ks: list,
              vs: list,
              attn_outputs: list,
              map_size: tuple) -> torch.Tensor:
    """
    生成Grad-Eclip热力图。
    
    Grad-Eclip是一种基于梯度的热力图生成方法，通过计算余弦相似度对注意力输出的梯度，
    结合查询-键相似度和值向量，生成能够突出显示与文本描述相关区域的热力图。
    
    输入参数：
        c (torch.Tensor): 余弦相似度分数（标量张量）
            示例: torch.tensor(0.85, requires_grad=True)
            说明: 必须是标量，且requires_grad=True，用于反向传播计算梯度
        
        qs (list): 查询向量列表，长度为n（提取的层数）
            示例: [torch.Tensor([197, 1, 512])]  # n=1时
            说明: 每个元素形状为 [seq_len, batch, embed_dim]
        
        ks (list): 键向量列表，长度为n
            示例: [torch.Tensor([197, 1, 512])]
        
        vs (list): 值向量列表，长度为n
            示例: [torch.Tensor([197, 1, 512])]
        
        attn_outputs (list): 注意力输出列表，长度为n
            示例: [torch.Tensor([197, 1, 512])]
            说明: 用于计算梯度
        
        map_size (tuple): 特征图尺寸 (feah, feaw)
            示例: (14, 14)  # 对于224x224输入，patch size 32
            说明: 用于将一维特征重塑为二维热力图
    
    输出结果：
        emap (torch.Tensor): 热力图张量，形状为 [feah, feaw]
            示例: torch.Tensor([14, 14])  # 14x14的热力图
            说明: 值越大表示该区域与文本描述越相关
    
    使用示例：
        >>> # 假设已经通过clip_encode_dense获取了中间特征
        >>> outputs, x_in, vs, qs, ks, attns, atten_outs, map_size = clip_encode_dense(
        ...     image, model, n=1
        ... )
        >>> 
        >>> # 计算图像和文本的余弦相似度
        >>> cosine_sim = (img_embedding @ text_features.T)[0, 0]  # 标量
        >>> cosine_sim.requires_grad_(True)
        >>> 
        >>> # 生成热力图
        >>> heatmap = grad_eclip(cosine_sim, qs, ks, vs, atten_outs, map_size)
        >>> print(heatmap.shape)  # torch.Size([14, 14])
    """
    tmp_maps = []
    for q, k, v, attn_output in zip(qs, ks, vs, attn_outputs):
        grad = torch.autograd.grad(
            c,
            attn_output,
            retain_graph=True)[0]
        
        grad_cls = grad[:1, 0, :]
        v_patch = v[1:, 0, :]
        cosine_qk = sim_qk(q, k).reshape(-1)
        tmp_maps.append((grad_cls * v_patch * cosine_qk[:, None]).sum(-1))
    
    emap = F.relu_(torch.stack(tmp_maps, dim=0)).sum(0)
    return emap.reshape(*map_size)


def grad_cam(c: torch.Tensor,
            feat: torch.Tensor,
            map_size: tuple) -> torch.Tensor:
    """
    使用最后注意力层的特征输出生成Grad-CAM热力图。
    
    Grad-CAM（Gradient-weighted Class Activation Mapping）是一种基于梯度的可视化方法，
    通过计算目标分数对特征图的梯度，生成能够显示模型关注区域的热力图。
    
    输入参数：
        c (torch.Tensor): 余弦相似度分数（标量张量）
            示例: torch.tensor(0.85, requires_grad=True)
            说明: 必须是标量，且requires_grad=True
        
        feat (torch.Tensor): 最后注意力层的特征张量
            示例: torch.Tensor([197, 1, 512])  # 197个token的特征
            说明: 形状为 [seq_len, batch, embed_dim]，包含class token和patch tokens
        
        map_size (tuple): 特征图尺寸 (feah, feaw)
            示例: (14, 14)
            说明: 用于将一维特征重塑为二维热力图
    
    输出结果：
        grad_cam (torch.Tensor): Grad-CAM热力图，形状为 [feah, feaw]
            示例: torch.Tensor([14, 14])
            说明: 值越大表示该区域对最终预测的贡献越大
    
    使用示例：
        >>> # 获取最后注意力层的输入特征
        >>> outputs, x_in, vs, qs, ks, attns, atten_outs, map_size = clip_encode_dense(
        ...     image, model, n=1
        ... )
        >>> 
        >>> # 计算相似度
        >>> cosine_sim = (img_embedding @ text_features.T)[0, 0]
        >>> cosine_sim.requires_grad_(True)
        >>> 
        >>> # 生成Grad-CAM热力图
        >>> heatmap = grad_cam(cosine_sim, x_in, map_size)
        >>> print(heatmap.shape)  # torch.Size([14, 14])
    """
    grad = torch.autograd.grad(
        c,
        feat,
        retain_graph=True)[0]
    
    grad_weight = grad.mean(0, keepdim=True)
    grad_cam = F.relu_((grad_weight * feat).sum(-1))
    grad_cam = grad_cam[1:].reshape(*map_size)
    
    return grad_cam


def self_attn(attns: list, map_size: tuple) -> torch.Tensor:
    """
    从注意力权重生成自注意力热力图。
    
    该函数提取最后一层注意力权重中，class token对所有patch token的注意力，
    直接作为热力图，显示模型自然关注哪些区域。
    
    输入参数：
        attns (list): 注意力权重列表，长度为n
            示例: [torch.Tensor([1, 197, 197])]  # n=1时
            说明: 每个元素形状为 [batch, seq_len, seq_len]，表示token之间的注意力权重
        
        map_size (tuple): 特征图尺寸 (feah, feaw)
            示例: (14, 14)
            说明: 用于将一维注意力权重重塑为二维热力图
    
    输出结果：
        attn_patch (torch.Tensor): 自注意力热力图，形状为 [feah, feaw]
            示例: torch.Tensor([14, 14])
            说明: 值表示class token对每个patch的注意力权重
    
    使用示例：
        >>> # 获取注意力权重
        >>> outputs, x_in, vs, qs, ks, attns, atten_outs, map_size = clip_encode_dense(
        ...     image, model, n=1
        ... )
        >>> 
        >>> # 生成自注意力热力图
        >>> heatmap = self_attn(attns, map_size)
        >>> print(heatmap.shape)  # torch.Size([14, 14])
    """
    attn_patch = attns[-1][0, :1, 1:].reshape(*map_size)
    return attn_patch

