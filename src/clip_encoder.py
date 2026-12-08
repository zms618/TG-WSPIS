"""
CLIP Encoder Module

This module contains functions for dense encoding using CLIP models,
including attention layer and dense feature extraction.

模块功能：
- attention_layer: 计算缩放点积注意力机制
- clip_encode_dense: 使用CLIP模型对图像进行密集编码，提取中间层特征

使用示例：
    import clip
    import torch
    from src.clip_encoder import clip_encode_dense
    
    # 加载CLIP模型
    model, preprocess = clip.load("ViT-B/32", device="cuda")
    
    # 准备输入图像 [batch_size, 3, 224, 224]
    image = torch.randn(1, 3, 224, 224).cuda()
    
    # 进行密集编码，提取最后1层的特征
    outputs, x_in, vs, qs, ks, attns, atten_outs, map_size = clip_encode_dense(
        image, model, n=1, clip_inres=224
    )
    # outputs: [1, 197, 512] - 最终输出特征
    # vs: [1] - 值向量列表
    # qs: [1] - 查询向量列表
    # ks: [1] - 键向量列表
    # map_size: (14, 14) - 特征图尺寸
"""

import torch
import torch.nn.functional as F


def attention_layer(q: torch.Tensor, 
                   k: torch.Tensor, 
                   v: torch.Tensor, 
                   num_heads: int = 1) -> tuple:
    """
    计算缩放点积注意力（Scaled Dot Product Attention）。
    
    该函数实现了Transformer中的多头注意力机制，通过查询(Query)、键(Key)和值(Value)
    计算注意力权重，并生成加权后的输出特征。
    
    输入参数：
        q (torch.Tensor): 查询张量，形状为 [tgt_len, bsz, embed_dim]
            - tgt_len: 目标序列长度（对于CLIP视觉编码器，通常是197，包括1个class token + 196个patch token）
            - bsz: 批次大小
            - embed_dim: 嵌入维度（例如512或768）
            示例: torch.randn(197, 1, 512)  # 197个token，批次大小为1，嵌入维度512
        
        k (torch.Tensor): 键张量，形状为 [tgt_len, bsz, embed_dim]
            示例: torch.randn(197, 1, 512)
        
        v (torch.Tensor): 值张量，形状为 [tgt_len, bsz, embed_dim]
            示例: torch.randn(197, 1, 512)
        
        num_heads (int): 注意力头数，默认为1
            示例: 1  # 单头注意力
    
    输出结果：
        attn_output (torch.Tensor): 注意力输出，形状为 [tgt_len, bsz, embed_dim]
            示例: torch.Tensor([197, 1, 512])  # 与输入q相同的形状
        
        attn_output_weights (torch.Tensor): 注意力权重矩阵，形状为 [bsz, tgt_len, tgt_len]
            示例: torch.Tensor([1, 197, 197])  # 表示每个token对其他token的注意力权重
    
    使用示例：
        >>> q = torch.randn(197, 1, 512)
        >>> k = torch.randn(197, 1, 512)
        >>> v = torch.randn(197, 1, 512)
        >>> attn_out, attn_weights = attention_layer(q, k, v, num_heads=1)
        >>> print(attn_out.shape)  # torch.Size([197, 1, 512])
        >>> print(attn_weights.shape)  # torch.Size([1, 197, 197])
    """
    tgt_len, bsz, embed_dim = q.shape
    head_dim = embed_dim // num_heads
    scaling = float(head_dim) ** -0.5
    q = q * scaling
    
    q = q.contiguous().view(tgt_len, bsz * num_heads, head_dim).transpose(0, 1)
    k = k.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
    v = v.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
    
    attn_output_weights = torch.bmm(q, k.transpose(1, 2))
    attn_output_weights = F.softmax(attn_output_weights, dim=-1)
    attn_output_heads = torch.bmm(attn_output_weights, v)
    
    assert list(attn_output_heads.size()) == [bsz * num_heads, tgt_len, head_dim]
    attn_output = attn_output_heads.transpose(0, 1).contiguous().view(tgt_len, bsz, embed_dim)
    attn_output_weights = attn_output_weights.view(bsz, num_heads, tgt_len, -1)
    attn_output_weights = attn_output_weights.sum(dim=1) / num_heads
    
    return attn_output, attn_output_weights


def clip_encode_dense(x: torch.Tensor, 
                     model: torch.nn.Module,
                     n: int,
                     clip_inres: int = None) -> tuple:
    """
    使用CLIP模型对输入图像进行密集编码，提取最后n个Transformer层的中间特征。
    
    该函数通过CLIP的视觉编码器处理图像，并提取注意力机制中的查询(q)、键(k)、值(v)
    以及注意力权重等中间变量，用于后续的热力图生成（如Grad-Eclip）。
    
    输入参数：
        x (torch.Tensor): 输入图像张量，形状为 [batch_size, 3, H, W]
            示例: torch.randn(1, 3, 224, 224)  # 批次大小1，RGB三通道，224x224分辨率
        
        model (torch.nn.Module): CLIP模型对象
            示例: clip.load("ViT-B/32", device="cuda")[0]  # 加载ViT-B/32模型
        
        n (int): 要提取的最后n个Transformer层数
            示例: 1  # 只提取最后一层
            示例: 3  # 提取最后3层
        
        clip_inres (int, optional): CLIP输入分辨率，如果为None则使用模型的默认分辨率
            示例: 224  # ViT-B/32的默认输入分辨率
            示例: None  # 自动使用model.visual.input_resolution
    
    输出结果：
        x (torch.Tensor): 最终输出特征，形状为 [batch_size, num_tokens, embed_dim]
            示例: torch.Tensor([1, 197, 512])  # 197个token（1个class token + 196个patch token）
        
        x_in (torch.Tensor): 最后n层的输入特征，形状为 [tgt_len, batch_size, embed_dim]
            示例: torch.Tensor([197, 1, 512])
        
        vs (list): 值向量列表，长度为n，每个元素形状为 [tgt_len, batch_size, embed_dim]
            示例: [torch.Tensor([197, 1, 512])]  # n=1时
        
        qs (list): 查询向量列表，长度为n，每个元素形状为 [tgt_len, batch_size, embed_dim]
            示例: [torch.Tensor([197, 1, 512])]
        
        ks (list): 键向量列表，长度为n，每个元素形状为 [tgt_len, batch_size, embed_dim]
            示例: [torch.Tensor([197, 1, 512])]
        
        attns (list): 注意力权重列表，长度为n，每个元素形状为 [bsz, tgt_len, tgt_len]
            示例: [torch.Tensor([1, 197, 197])]
        
        atten_outs (list): 注意力输出列表，长度为n，每个元素形状为 [tgt_len, batch_size, embed_dim]
            示例: [torch.Tensor([197, 1, 512])]
        
        map_size (tuple): 特征图尺寸 (feah, feaw)
            示例: (14, 14)  # 对于224x224输入，经过patch embedding后为14x14
    
    使用示例：
        >>> import clip
        >>> import torch
        >>> 
        >>> # 加载模型
        >>> model, preprocess = clip.load("ViT-B/32", device="cuda")
        >>> 
        >>> # 准备输入
        >>> image = torch.randn(1, 3, 224, 224).cuda()
        >>> 
        >>> # 进行密集编码
        >>> outputs, x_in, vs, qs, ks, attns, atten_outs, map_size = clip_encode_dense(
        ...     image, model, n=1, clip_inres=224
        ... )
        >>> 
        >>> print(f"输出特征形状: {outputs.shape}")  # [1, 197, 512]
        >>> print(f"特征图尺寸: {map_size}")  # (14, 14)
        >>> print(f"查询向量数量: {len(qs)}")  # 1
        >>> print(f"注意力权重形状: {attns[0].shape}")  # [1, 197, 197]
    """
    vision_width = model.visual.transformer.width
    vision_heads = vision_width // 64
    clip_ksize = model.visual.conv1.kernel_size
    
    if clip_inres is None:
        clip_inres = model.visual.input_resolution
    
    # Modified from CLIP
    x = x.to(dtype=model.visual.conv1.weight.dtype)
    x = model.visual.conv1(x)
    feah, feaw = x.shape[-2:]
    
    x = x.reshape(x.shape[0], x.shape[1], -1)
    x = x.permute(0, 2, 1)
    class_embedding = model.visual.class_embedding.to(x.dtype)
    x = torch.cat([class_embedding + torch.zeros(x.shape[0], 1, x.shape[-1]).to(x), x], dim=1)
    
    # Scale position embedding as the image w-h ratio
    pos_embedding = model.visual.positional_embedding.to(x.dtype)
    tok_pos, img_pos = pos_embedding[:1, :], pos_embedding[1:, :]
    pos_h = clip_inres // clip_ksize[0]
    pos_w = clip_inres // clip_ksize[1]
    
    assert img_pos.size(0) == (pos_h * pos_w), \
        f"the size of pos_embedding ({img_pos.size(0)}) does not match resolution shape pos_h ({pos_h}) * pos_w ({pos_w})"
    
    img_pos = img_pos.reshape(1, pos_h, pos_w, img_pos.shape[1]).permute(0, 3, 1, 2)
    img_pos = torch.nn.functional.interpolate(img_pos, size=(feah, feaw), mode='bicubic', align_corners=False)
    img_pos = img_pos.reshape(1, img_pos.shape[1], -1).permute(0, 2, 1)
    pos_embedding = torch.cat((tok_pos[None, ...], img_pos), dim=1)
    x = x + pos_embedding
    x = model.visual.ln_pre(x)
    
    x = x.permute(1, 0, 2)  # NLD -> LND
    x = torch.nn.Sequential(*model.visual.transformer.resblocks[:-n])(x)
    
    attns = []
    atten_outs = []
    vs = []
    qs = []
    ks = []
    
    for TR in model.visual.transformer.resblocks[-n:]:
        x_in = x
        x = TR.ln_1(x_in)
        linear = torch._C._nn.linear
        q, k, v = linear(x, TR.attn.in_proj_weight, TR.attn.in_proj_bias).chunk(3, dim=-1)
        attn_output, attn = attention_layer(q, k, v, 1)  # vision_heads=1
        attns.append(attn)
        atten_outs.append(attn_output)
        vs.append(v)
        qs.append(q)
        ks.append(k)
        
        x_after_attn = linear(attn_output, TR.attn.out_proj.weight, TR.attn.out_proj.bias)
        x = x_after_attn + x_in
        x = x + TR.mlp(TR.ln_2(x))
    
    x = x.permute(1, 0, 2)  # LND -> NLD
    x = model.visual.ln_post(x)
    x = x @ model.visual.proj
    
    return x, x_in, vs, qs, ks, attns, atten_outs, (feah, feaw)

