# Final Project · NumPy OpenCLIP 双塔检索

用 NumPy 复现 OpenCLIP ViT-B/32 的图像塔和文本塔：图像 [B,3,224,224]、文本 [B,77] 各编码成
[B,512] 单位向量，再用余弦相似度做“文字找图 / 图找文”。

## 环境

```bash
python -m pip install numpy pillow
```

权重 `openclip.npz` 和 `demo_data/` 随附件提供（体积大，不放进仓库）。

## 怎么用

在项目根目录（`test.py` 所在那一层）执行：

```bash
python test.py --check                              # 对照参考做数值检查 + 10 个检索用例
python test.py --text "a person riding a bicycle"   # 文字找图
python test.py --image demo_data/images/xxx.jpg     # 图找文
python test.py                                      # 交互模式，输入 q 退出
```

## 结果保存在哪里

- 命令行直接打印：文字查返回图片路径；图片查返回 caption 和 headline。
- 加 `--output results` 导出到 `results/`（图片、txt、results.json）。

## 目录

```text
image_encoder.py / text_encoder.py / clip.py   图像塔、文本塔、相似度与损失
preprocess_image.py / preprocess_text.py       预处理（提供）
test.py                                        数值检查与检索入口
openclip.npz / demo_data/                      权重与 demo 数据
```
