import math
import numpy as np


class LayerNorm:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        """Provided: Normalize each token's features; input/output [B,L,D]."""
        # Step 1: Average the last axis and retain it for broadcasting; [B,L,1].
        mean = x.mean(axis=-1, keepdims=True)

        # Step 2: Subtract the mean from each feature; [B,L,D].
        centered = x - mean

        # Step 3: Average squared deviations to obtain the variance; [B,L,1].
        variance = (centered * centered).mean(axis=-1, keepdims=True)

        # Step 4: Divide by sqrt(variance + 1e-5) to avoid division by zero.
        normalized = centered / np.sqrt(variance + 1e-5)

        # Step 5: Apply the learned scale and bias by broadcasting; [B,L,D].
        return normalized * self.weight + self.bias


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # [3D]
        self.out_weight = weights[prefix + '.out_proj.weight'] # [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads                  # 64

    def split_heads(self, x):
        """TODO-02: Split D features into H heads; D=768,H=12 or D=512,H=8."""
        # Step 1: Separate head and feature axes; [B,L,D] -> [B,L,H,64]. [TODO-02]
        # 把最后一维 D 拆成 (H, 64)：第 3 轴是头编号，第 4 轴是头内 64 维。
        # 这里只是 reshape，不改变元素顺序，所以每个头拿到的是连续的一段特征。
        batch, length, width = x.shape
        split = x.reshape(batch, length, self.heads, self.head_dim)

        # Step 2: Move the head axis before tokens; [B,L,H,64] -> [B,H,L,64]. [TODO-02]
        # 把第 2 轴 (H) 换到第 1 轴的后面，每个头拥有完整的 [L,64] 序列；
        # token 的顺序保持不变，批量轴始终在最前面。
        return split.transpose(0, 2, 1, 3)

    def __call__(self, x, causal=False):
        """TODO-03: Compute H-head attention; input/output [B,L,D]."""
        batch, length, width = x.shape
        # Step 1: Apply the combined linear projection; [B,L,D] -> [B,L,3D]. [TODO-03]
        # Original OpenCLIP linear weights are [out,in], so use weight.T.
        # Q/K/V 三套权重拼在 in_proj_weight [3D,D] 里，一次矩阵乘就同时得到三份。
        qkv = x @ self.qkv_weight.T + self.qkv_bias

        # Step 2: Slice the last axis into three D-feature arrays Q, K and V. [TODO-03]
        # 沿最后一维切成三段，每段 [B,L,D]：前 D 是 Q，中间 D 是 K，最后 D 是 V。
        q = qkv[:, :, :width]
        k = qkv[:, :, width:2 * width]
        v = qkv[:, :, 2 * width:]

        # Step 3: Split each array into H heads; [B,L,D] -> [B,H,L,64]. (provided)
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        # Step 4: Transpose K's last two axes; [B,H,L,64] -> [B,H,64,L]. [TODO-03]
        # 只交换最后两个轴：批与头的分组不动，每个头单独做自己的 LxL 打分。
        k_t = k.transpose(0, 1, 3, 2)

        # Step 5: Multiply Q by K-transposed and divide by sqrt(64); [B,H,L,L]. [TODO-03]
        # Q[B,H,L,64] @ K^T[B,H,64,L] = [B,H,L,L]；除以 sqrt(64)=8 防止点积过大。
        # 注意用 float32 标量：若用 float64 标量会把整条计算链悄悄升成 float64。
        scale = np.float32(np.sqrt(self.head_dim))
        scores = (q @ k_t) / scale

        # Step 6: This OpenCLIP checkpoint has no text padding-key mask. (provided)
        # Causal attention prevents future PAD tokens from affecting the EOT token.

        # Step 7: For causal text attention, hide keys after each query position. (provided)
        # A query at position i can only see keys 0 through i.
        if causal:
            for query in range(x.shape[1]):
                scores[:, :, query, query + 1:] = -1e9

        # Step 8: Subtract each row's maximum before exponentiating; [B,H,L,1]. [TODO-03]
        # 每行减去自己的最大值，指数不会溢出，softmax 的数值稳定写法。
        row_max = scores.max(axis=-1, keepdims=True)

        # Step 9: Exponentiate the shifted scores; [B,H,L,L]. [TODO-03]
        exp_scores = np.exp(scores - row_max)

        # Step 10: Divide by each row's sum to obtain attention probabilities. [TODO-03]
        # 每一行归一化成和为 1 的权重，即每个位置对其他位置的注意力分布。
        attention = exp_scores / exp_scores.sum(axis=-1, keepdims=True)

        # Step 11: Weight the values by these probabilities; [B,H,L,64]. [TODO-03]
        # 权重 [B,H,L,L] @ V[B,H,L,64]：每个位置按权重混合所有位置的 V。
        context = attention @ v

        # Step 12: Move tokens before heads; [B,H,L,64] -> [B,L,H,64]. [TODO-03]
        # 与 split_heads 相反，把 token 轴换回头前面，准备拼回 D 维。
        context = context.transpose(0, 2, 1, 3)

        # Step 13: Join H heads back into D features; [B,L,H,64] -> [B,L,D]. [TODO-03]
        merged = context.reshape(batch, length, width)

        # Step 14: Apply the output linear projection; [B,L,D]. [TODO-03]
        # out_proj 同样是 [out,in] 存储，右乘 weight.T 并加 bias。
        return merged @ self.out_weight.T + self.out_bias

class GELU:
    def __call__(self, x):
        """Provided: Exact OpenCLIP GELU using basic loops and standard-library erf."""
        # Step 1: Flatten the array to visit scalar values with a plain Python loop.
        values = x.reshape(-1)
        activated = []

        # Step 2: Evaluate erf(x/sqrt(2)); math.erf is a Python standard-library function.
        divisor = math.sqrt(2.0)
        for value in values:
            activated.append(math.erf(float(value) / divisor))

        # Step 3: Restore the original shape and float32 dtype.
        erf_values = np.array(activated, dtype='float32').reshape(x.shape)

        # Step 4: Apply GELU(x)=0.5*x*(1+erf(x/sqrt(2))), matching the actual weights.
        return 0.5 * x * (1.0 + erf_values)


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'],weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'],weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights,prefix+'.attn',heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']  # [4D,D]
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']  # [D,4D]
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        """TODO-04: Connect attention, MLP and residual paths; [B,L,D]."""
        # Step 1: Normalize features before attention; [B,L,D]. [TODO-04]
        # Pre-norm 结构：先做 LayerNorm 再进注意力，残差用的是没归一化的 x。
        normalized = self.norm1(x)

        # Step 2: Run attention with the supplied causal settings. [TODO-04]
        # 图像塔 causal=False（全可见），文本塔 causal=True（只能看前面）。
        attention = self.attention(normalized, causal=causal)

        # Step 3: Add the attention output to the original input (first residual). [TODO-04]
        x = x + attention

        # Step 4: Normalize again before the MLP; [B,L,D]. [TODO-04]
        normalized = self.norm2(x)

        # Step 5: Apply the first linear layer; [B,L,D] -> [B,L,4D]. [TODO-04]
        hidden = normalized @ self.fc1_weight.T + self.fc1_bias

        # Step 6: Apply GELU to the 4D hidden features. [TODO-04]
        hidden = self.gelu(hidden)

        # Step 7: Apply the second linear layer; [B,L,4D] -> [B,L,D]. [TODO-04]
        update = hidden @ self.fc2_weight.T + self.fc2_bias

        # Step 8: Add the MLP output to x (second residual); [B,L,D]. [TODO-04]
        return x + update

class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072) # [768,3072]
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']             # [50,768]
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = []
        for layer in range(12):
            prefix = 'visual.transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 12))
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']                           # [768,512]

    def patchify(self, images):
        """TODO-01: Split [B,3,224,224] into forty-nine 32x32 patches; [B,49,3072]."""
        batch = images.shape[0]
        # Step 1: Separate patch-grid axes from pixels; [B,3,7,32,7,32]. [TODO-01]
        # 224 = 7*32：把 H、W 各拆成 (7 个格子, 32 个像素)，得到 6 维视图。
        grid = images.reshape(batch, 3, 7, 32, 7, 32)

        # Step 2: Put patch rows/columns before patch pixels; [B,7,7,3,32,32]. [TODO-01]
        # 把两个格子轴 (7,7) 提到前面，通道放到每块内部最前，块内再按 H、W 排。
        patches = grid.transpose(0, 2, 4, 1, 3, 5)

        # Step 3: Flatten in row-major patch order; 49 patches, 3*32*32=3072 pixels. [TODO-01]
        # 按行优先把 7x7 个 patch 拉平成 49 行，每行 3*32*32=3072 个像素值。
        return patches.reshape(batch, 49, 3072)

    def embed(self, images):
        """TODO-05: Build visual tokens and add learned positions; [B,50,768]."""
        # Step 1: Turn the pixels into forty-nine patch vectors; [B,49,3072]. (provided)
        patches = self.patchify(images)

        # Step 2: Project each patch to 768 features; [B,49,768]. [TODO-05]
        # The original patch convolution has no bias and uses [out,in] weights.
        raise NotImplementedError("TODO-05 Step 2")

        # Step 3: Repeat the CLS token for every image; [1,1,768] -> [B,1,768]. (provided)
        cls = np.tile(self.cls, (images.shape[0], 1, 1))

        # Step 4: Prepend CLS to the patch sequence; [B,50,768]. [TODO-05]
        raise NotImplementedError("TODO-05 Step 4")

        # Step 5: Add the learned position vectors by broadcasting; [B,50,768]. [TODO-05]
        raise NotImplementedError("TODO-05 Step 5")

    def __call__(self, images):
        """TODO-06: Return unit-length image vectors; [B,512]."""
        # Step 1: Build patch/CLS embeddings; [B,50,768]. (provided)
        x = self.embed(images)

        # Step 2: Normalize the visual tokens before the Transformer. [TODO-06]
        raise NotImplementedError("TODO-06 Step 2")

        # Step 3: Run all 12 Transformer layers with all image tokens visible. [TODO-06]
        raise NotImplementedError("TODO-06 Step 3")

        # Step 4: Select CLS at token zero; [B,50,768] -> [B,768]. [TODO-06]
        raise NotImplementedError("TODO-06 Step 4")

        # Step 5: Normalize CLS, then project into the shared space; [B,512]. [TODO-06]
        # visual.proj is already [in,out], so do NOT transpose it.
        raise NotImplementedError("TODO-06 Step 5")

        # Step 6: Sum squared features, then take sqrt for row lengths; [B,1]. [TODO-06]
        raise NotImplementedError("TODO-06 Step 6")

        # Step 7: Clamp lengths below 1e-12 with boolean indexing. [TODO-06]
        raise NotImplementedError("TODO-06 Step 7")

        # Step 8: Divide each vector by its length using broadcasting; [B,512]. [TODO-06]
        raise NotImplementedError("TODO-06 Step 8")

