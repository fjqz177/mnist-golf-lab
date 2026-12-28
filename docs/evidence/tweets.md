# 原始资料摘录（可审计）

来源均通过 FxTwitter 公共 API v2 在 2026-12-28 读取；以下保留原始文本（包括代码中的换行与标点）。
文章正文：[机器之心转载页](https://mp.weixin.qq.com/s/bPr3ckCtJoHXJO38yUYjzw)。

## @MilesCranmer — 2137236204248764563
- 时间：Sun Dec 27 17:16:33 +0000 2026
- 链接：https://x.com/MilesCranmer/status/2137236204248764563

```text
I made the world's smallest MNIST classifier (95% in 154 bytes, weights included)!

from numpy import*
d=gradient
p=argmin([*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"]**c_[11:21]@
fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])

Found with Astra + PySR. How it works:
```

## @SolsticeEm73365 — 2137307196853739661
- 时间：Sun Dec 27 21:58:39 +0000 2026
- 链接：https://x.com/SolsticeEm73365/status/2137307196853739661

```text
@MilesCranmer It used to be yours, yes. Unfortunately, it's mine now 😄 147 bytes, 95.26% on test.

from numpy import*
d=gradient
p=argmin([*b" u (:&hIWY!Wra./QZK1I-ffSx{3*}skoQS+&zwO0z&SsG}].b%Sv~"]**c_[11:21]@
fft.irfftn(X*d(d(X))).T[:3,:3].flat)
```

## @SolsticeEm73365 — 2137352725448818863
- 时间：Mon Dec 28 00:59:34 +0000 2026
- 链接：https://x.com/SolsticeEm73365/status/2137352725448818863

```text
Unfortunately, the title is still mine. This time I had to beat my own record 😄

Yours: 154 bytes, 95.11%
Mine: 147 bytes, 95.26%
Also mine: 130 bytes, 96.66%

Same 10,000 test digits, weights still included.

14ŒR÷3¶ḋ¢ḋ¢×¢:FS$ṙ"@µ,ZḊI+2\€Ɗ€Z€2¦ŒċP€ḋþ⁹×þ5÷⁵ÆSƊ¤$⁺F¶“ƒḃ{z,V@zZẏSḌƈṗ`1]%ṀƥWṡạÇṁṙżẇ(|+Ƥẇ=Ạ2°ȷÐ|Ỵ)ṙ;tⱮÆtẋpṇtÑṗƤȮṂy÷ƲçÞ]2‘*þ⁵ÆSḋÇM’
```

## @MilesCranmer — 2137489204334506114
- 时间：Mon Dec 28 10:01:53 +0000 2026
- 链接：https://x.com/MilesCranmer/status/2137489204334506114

```text
Self-imposed rules:
* Only Python. Using a "golf language" to compress things is much less interesting than finding algorithmic improvements.
* Only printable ASCII characters.
* Only import is numpy. I consider this reasonable because it's found in most environments and handles basic numerical processing. Using pylab to shorten the fft module doesn't count (astra suggested this, which I rejected).
* No fitting weights on the test set. (This one relies on trust!)
```

## @SolsticeEm73365 — 2137421641131171881
- 时间：Mon Dec 28 05:33:25 +0000 2026
- 链接：https://x.com/SolsticeEm73365/status/2137421641131171881

```text
@_cherki82_ There are zero imports in the 130-byte version. Just raw arithmetic, dot products, and sin(). (The numpy import in the thumbnail is the old 154B baseline.)
```

## @SolsticeEm73365 — 2137490076527468793
- 时间：Mon Dec 28 10:05:21 +0000 2026
- 链接：https://x.com/SolsticeEm73365/status/2137490076527468793

```text
Strictly on the 60k train split. We treated finding the byte string like MIMO decoding: fit a norm-matched continuous model + quadratic surrogate, searched the discrete codebook with large K-best beam search (B=100k+) & AVX-512 C++ Parallel Tempering, then polished directly on 60k train accuracy.
```

## @SolsticeEm73365 — 2137521440400249322
- 时间：Mon Dec 28 12:09:59 +0000 2026
- 链接：https://x.com/SolsticeEm73365/status/2137521440400249322

```text
@kellogsfan_68 Zero hidden units — it's a linear classifier over fixed handcrafted features (deskewed gradient/projection features). All 10 class weight vectors are generated on the fly via sin(c^m) from a single compact byte string (64 bytes in the 130B version, 47 bytes in my new 88B one).
```

## @SolsticeEm73365 — 2137431230404755893
- 时间：Mon Dec 28 06:11:31 +0000 2026
- 链接：https://x.com/SolsticeEm73365/status/2137431230404755893

```text
@ttywisp @real_k2zoo Yes, all of them are on the standard 10,000-image MNIST test split. The 130-byte model gets 96.66% on test, trained on the 60k train split only.
```

## 说明

- 原帖和 147 字节推文的显示文本在 `@` 后多了一个换行；把 `@` 与 `fft.irfftn` 接在同一行即得到 154/147 字节的三行代码。
- 130 字节推文正文最后一行是 130 个 Jelly 码表字符；它等价于 130 个码表字节，但按 UTF-8 存储为 242 字节。
- 130 字节作者明确说明它不是 numpy 程序，而是 Jelly 程序，使用去倾斜梯度投影特征和 `sin(c^m)` 生成权重，训练时只用 60,000 张训练图。
- 本文没有复现文中仅作为背景提到的 993 字节（99.25%）和 1957 字节（99.41%）模型。
