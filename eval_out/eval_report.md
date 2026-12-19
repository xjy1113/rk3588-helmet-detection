# 安全帽检测级联评测报告（RK3588 YOLO + KS20 vLLM）

生成时间：2026-12-19 06:14:03

## 评测配置

- YOLO 模型：`./models/helmet_rk3588_i8_normal.rknn`（RK3588 NPU，conf=0.35，nms=0.45，NPU 核心 0）
- 复核大模型：`qwen3.5`（登临 KS20，并发 4，送检图最大边 640 px）
- 数据集划分：test, valid（Hard Hat Workers v5；valid 集在训练时用于挑选最佳轮次，YOLO 指标略偏乐观）
- 口径：图片级，标注含 ≥1 个 head 即为真违规；仅 YOLO 报警图送大模型复核，与线上级联逻辑一致

## 一、核心结论：大模型复核效果

| 指标 | test | valid | 合并 |
|---|---|---|---|
| YOLO 报警图片数 | 138 | 269 | 407 |
| 　其中 真违规 | 127 | 240 | 367 |
| 　其中 误报 | 11 | 29 | 40 |
| 大模型成功复核数 | 138 | 269 | 407 |
| 复核失败 / 未完成 | 0 | 0 | 0 |
| YOLO 报警准确率（复核前） | 92.0% | 89.2% | 90.2% |
| **级联报警准确率（复核后）** | 93.7% | 90.1% | 91.3% |
| **误报过滤率（误报降低比例）** | 27.3% | 17.2% | 20.0% |
| **真违规保留率** | 92.9% | 91.2% | 91.8% |
| 报警总量下降比例 | 8.7% | 9.7% | 9.3% |

> 误报过滤率 = 被大模型否决的误报 ÷ YOLO 误报；真违规保留率 = 被大模型确认的真违规 ÷ YOLO 真违规。

## 二、复核明细（混淆矩阵）

| 指标 | test | valid | 合并 |
|---|---|---|---|
| 真违规 → 大模型确认（正确保留） | 118 | 219 | 337 |
| 真违规 → 大模型判合规（错杀） | 9 | 21 | 30 |
| 误报 → 大模型判合规（成功过滤） | 3 | 5 | 8 |
| 误报 → 大模型确认（漏过） | 8 | 24 | 32 |

## 三、未戴帽人数计数准确性（YOLO 报警图上）

| 指标 | test | valid | 合并 |
|---|---|---|---|
| YOLO 计数完全正确比例 | 68.8% | 60.6% | 63.4% |
| 大模型计数完全正确比例 | 52.6% | 44.7% | 47.5% |
| YOLO 计数平均绝对误差（人） | 0.47 | 0.61 | 0.56 |
| 大模型计数平均绝对误差（人） | 0.92 | 0.89 | 0.90 |

## 四、YOLO 目标级精度（RK3588 INT8，IoU≥0.5）

| 指标 | test | valid | 合并 |
|---|---|---|---|
| 未戴帽 head Precision | 93.2% | 90.5% | 91.5% |
| 未戴帽 head Recall | 94.6% | 94.2% | 94.4% |
| 戴帽 helmet Precision | 95.7% | 95.3% | 95.4% |
| 戴帽 helmet Recall | 94.5% | 94.6% | 94.5% |
| head 标注目标数 | 726 | 1339 | 2065 |
| helmet 标注目标数 | 1915 | 3913 | 5828 |

## 五、性能

| 指标 | 数值 |
|---|---|
| YOLO NPU 推理耗时 平均 / P95 | 16.85 / 18.38 ms |
| YOLO 单张总耗时（含前后处理）平均 / P95 | 21.87 / 26.23 ms |
| YOLO 等效帧率 | 45.7 FPS |
| 大模型单次复核时延 平均 | 9.19 s |
| 大模型单次复核时延 P50 / P95 / 最大 | 8.96 / 12.03 / 14.11 s |
| 平均输入 / 输出 tokens | 222 / 26.0 |
| 大模型复核吞吐（并发 4） | 23.9 张/分钟 |

> 时延在 4 路并发下测得，会高于单请求时延；如需单请求时延可用 `--workers 1` 重跑。

## 六、背景信息（不计入考核）

- test：共 706 张，真违规 140 张，全员戴帽 566 张；YOLO 漏报 13 张（级联架构无法补救，本次不考核）
- valid：共 1413 张，真违规 256 张，全员戴帽 1157 张；YOLO 漏报 16 张（级联架构无法补救，本次不考核）
- 合并：共 2119 张，真违规 396 张，全员戴帽 1723 张；YOLO 漏报 29 张（级联架构无法补救，本次不考核）

## 七、典型错例（便于人工复查）

### 真违规被大模型错杀（共 30 张，最多列 30 张）

| 划分 | 图片 | 真值未戴 | YOLO未戴 | 大模型输出 |
|---|---|---|---|---|
| test | 005358_jpg.rf.3c48e7df74784ceed5941050a07a8d9b.jpg | 1 | 1 | json {"p": 8, "h": 8, "u": 0, "ok": true}  |
| test | 005429_jpg.rf.081c7beb14922c80022b45c3da3df747.jpg | 1 | 1 | {"p": 9, "h": 9, "u": 0, "ok": true} |
| test | 005486_jpg.rf.1b5e608a09b7396fbc08a413fc608791.jpg | 1 | 1 | json {"p":11,"h":11,"u":0,"ok":true}  |
| test | 005634_jpg.rf.486eca7c67c9f38a5275a162f5d75e16.jpg | 5 | 5 | json {"p":6,"h":0,"h":6,"ok":true}  |
| test | 005710_jpg.rf.925f25d138b5f75b907d9c4ab7f4f710.jpg | 3 | 3 | {"p":3,"h":3,"u":0,"ok":true} |
| test | 005812_jpg.rf.d17a2e8b8d949d535796b7dd58a2052d.jpg | 1 | 1 | json {"p": 14, "h": 14, "u": 0, "ok": true}  |
| test | 005857_jpg.rf.b695cce6f5a757328c4181190c8dca6d.jpg | 13 | 14 | 技术方案中，未检测到任何人员佩戴安全帽。  json {   "p": 13,   "h": 0,   "u |
| test | 005883_jpg.rf.7d661410720fe08f6d81ed8bb1afbf37.jpg | 2 | 1 | json {"p": 8, "h": 8, "u": 0, "ok": true}  |
| test | 005987_jpg.rf.83c4d034839f812d57b631ee8c2f66d2.jpg | 13 | 11 | {"p": 15, "h": 0, "ok": true} |
| valid | 004958_jpg.rf.1ead8473b0d29b26e6243507fc31bae2.jpg | 4 | 3 |  Bloated code block detected.  json {   "h": 1,   "u": 0,   "ok": true }  |
| valid | 005204_jpg.rf.7f20d2c7a4a39ac40ae73488ff7eb3b5.jpg | 2 | 2 | 因素的影响，导致模型在识别安全帽时出现偏差。  json {   "p": 6,   "h": 5,   "u |
| valid | 005269_jpg.rf.6826450c47a2e8f95b3efbcb230b021c.jpg | 10 | 11 | 受限于图像清晰度，无法准确识别所有人员是否佩戴安全帽。 {"p":10,"h":0,"ok":true} |
| valid | 006022_jpg.rf.8933d9dc89bc423669b1cc9b589cb5a5.jpg | 2 | 2 | json {"p":7,"h":7,"u":0,"ok":true}  |
| valid | 006091_jpg.rf.eb1abc600165d13dad2a00f6e64e27e5.jpg | 8 | 8 | json {"p":9,"h":0,"ok":true}  |
| valid | 006138_jpg.rf.792e68a1704b68a444b4d2ca6f58f55d.jpg | 7 | 8 | 无论你是想问“图中人员是否佩戴安全帽”还是“图中人员是否佩戴安全帽”，答案都是否定的。  json {"p":7,"ok":true} |
| valid | 006179_jpg.rf.0764402e9d3f341e65ac6a2e47eed85f.jpg | 2 | 2 |  (\ {"p":11,"h":11,"u":0,"ok":true} |
| valid | 006194_jpg.rf.b157a98f9290e3d0300d696fc0b33b87.jpg | 1 | 1 | json {"p":11,"h":11,"u":0,"ok":true}  |
| valid | 006224_jpg.rf.b659dc0fd6ede237e011396867826736.jpg | 1 | 1 | json {"p": 11, "h": 11, "u": 0, "ok": true}  |
| valid | 006323_jpg.rf.d82b570422033b8e2f065a60aa0fcdae.jpg | 1 | 1 | json {"p":5,"h":5,"u":0,"ok":true}  |
| valid | 006464_jpg.rf.d905b415b5543d8f3f040282f4ccb52f.jpg | 1 | 1 | {"p":7,"h":7,"u":0,"ok":true} |
| valid | 006552_jpg.rf.bcd4ca09ad47771c790ea8f957291a8d.jpg | 1 | 1 | json {"p":9,"h":9,"u":0,"ok":true}  |
| valid | 006579_jpg.rf.be75d6499c9e4f156406442e25a9da4e.jpg | 4 | 4 | json {"p":4,"h":0,"d":4,"ok":true}  |
| valid | 006584_jpg.rf.036c25cfdeead6b68fbed56b6ea1e5c4.jpg | 5 | 5 | menhua@163.com json {   "p": 8,   "h": 2,   "h": 2, |
| valid | 006621_jpg.rf.84e1c151ba49e72da249ff334b0a93c5.jpg | 9 | 9 | stitu json {     "p": 9,     "h": 0,     "d": 9,     "s": false |
| valid | 006639_jpg.rf.791e1d67df57f2ffaacd3b41590b9a8e.jpg | 1 | 1 | {"p": 4, "h": 4, "u": 0, "ok": true} |
| valid | 006709_jpg.rf.1577b3a60d06673c91032d1fb9c67de5.jpg | 1 | 1 | <think>  </think>  json {"p":2,"h":2,"u":0,"ok":true}  |
| valid | 006789_jpg.rf.cb25dd14cf4b8428a6458b5ae2bfe525.jpg | 9 | 8 | 简章JSON数据如下：  json {   "帽数": 0,   "未戴数": 7,   "ok": true  |
| valid | 006882_jpg.rf.7ad07904310627b8ac8c248063761761.jpg | 8 | 7 | json {"p":10,"h":0,"ok":true}  |
| valid | 006920_jpg.rf.d47b04b052c8aa6aea6905fe14c199e5.jpg | 1 | 1 | json {"p":9,"h":9,"u":0,"ok":true}  |
| valid | 007000_jpg.rf.7fbfec20046bb5ba5e3780b69b4ccd4a.jpg | 1 | 1 | json {"p":6,"h":6,"u":0,"ok":true}  |

### 误报未被大模型过滤（共 32 张，最多列 30 张）

| 划分 | 图片 | 真值未戴 | YOLO未戴 | 大模型输出 |
|---|---|---|---|---|
| test | 005382_jpg.rf.06fabfebc92f2ac8385035ea58b520b8.jpg | 0 | 1 | json {"p":6,"h":4,"u":2,"ok":false}  |
| test | 005428_jpg.rf.4ac87808f5591d63e110ecdd793b94b1.jpg | 0 | 6 | json {"p":10,"h":2,"u":8,"ok":false}  |
| test | 005507_jpg.rf.c6c2fcf3826ca17ff39b5182e9127b04.jpg | 0 | 1 | json {"p": 7, "h": 1, "u": 6, "ok": false}  |
| test | 005582_jpg.rf.5335aaa3735a730070f6e96f5b3bc236.jpg | 0 | 1 | json {"p":8,"h":7,"u":1,"ok":false}  |
| test | 005612_jpg.rf.77fd737dba036af3bf8bd3bd2e0fa36d.jpg | 0 | 4 | json {"p":14,"h":12,"u":2,"ok":true}  |
| test | 005707_jpg.rf.df47ce0a2d4d1ba50c4e3668070a84a8.jpg | 0 | 1 | {"p":5,"h":4,"u":1,"u":false} |
| test | 005831_jpg.rf.6ef509ae3b53d71617db3f4a7a1507a4.jpg | 0 | 1 | ough  json {   "p": 7,   "h": 6,   "u": 1,   "ok": true |
| test | 005970_jpg.rf.16ddaea2107996071da7bbca9746c8e0.jpg | 0 | 2 | {"p":3,"h":1,"u":2,"ok":false} |
| valid | 004988_jpg.rf.ce98cb7a4d6fd2f8f05b92bb44b45b29.jpg | 0 | 1 | <think>  </think>  json {"p":2,"h":1,"u":1,"ok":false}  |
| valid | 005082_jpg.rf.2f805a3d709b476988b394f4bf06c59e.jpg | 0 | 1 | {"p":4,"h":3,"u":1,"ok":false} |
| valid | 005085_jpg.rf.29b9169714a690116ec43ddde632fb3e.jpg | 0 | 2 | json {"p":6,"h":5,"u":1,"ok":false}  |
| valid | 005096_jpg.rf.afbc0fb7a66569a4a8bd656d43f24f3c.jpg | 0 | 4 | json {"p":13,"h":11,"u":2,"ok":false}  |
| valid | 005150_jpg.rf.ffd1a31b373eb8d28da1e5f3e383e16e.jpg | 0 | 9 | json {"p": 10, "h": 1, "u": 9, "ok": false}  |
| valid | 005208_jpg.rf.4dbf4b22dc7ab7e96255a09f7c0e8dad.jpg | 0 | 1 | json {"p":6,"h":5,"u":1,"ok":false}  |
| valid | 005250_jpg.rf.760fa215f992a751cf8eaedf5b6b8ed5.jpg | 0 | 4 | {"p": 8, "h": 5, "u": 3, "ok": false} |
| valid | 005263_jpg.rf.52c6ef05b5c318955eec88561884f837.jpg | 0 | 1 | json {"p":2,"h":1,"u":1,"ok":false}  |
| valid | 005265_jpg.rf.a7fac2f276c816494643cb96bc87d1fd.jpg | 0 | 1 | <think>  </think>  json {"p":3,"h":2,"u":1,"ok":false}  |
| valid | 006043_jpg.rf.008aebd48f3871fdb2878c5b0c2b1552.jpg | 0 | 1 | json {"p":3,"h":1,"u":2,"ok":false}  |
| valid | 006058_jpg.rf.299c0f600e896cec63df69986097b416.jpg | 0 | 1 | {"p": 8, "h": 7, "u": 1, "ok": false} |
| valid | 006076_jpg.rf.72ecaf9855c8fa49e7c16e4d8c034ce9.jpg | 0 | 6 | json {"p": 15, "h": 6, "u": 9, "ok": false}  |
| valid | 006077_jpg.rf.4d5e12b16780afc14c4f4e054f5e9193.jpg | 0 | 1 | json {"p": 8, "h": 7, "u": 1, "ok": false}  |
| valid | 006187_jpg.rf.fea96bd16c1c099af93be0c7cf37e7d5.jpg | 0 | 2 | json {"p":11,"h":10,"u":1,"ok":false}  |
| valid | 006339_jpg.rf.decb39ffdeaa086665c0b55762fc3179.jpg | 0 | 1 | json {"p":8,"h":6,"u":2,"ok":false}  |
| valid | 006360_jpg.rf.1516e799fb4e9f0eca2a5d13c2700b01.jpg | 0 | 1 |  energies: json {   "p": 5,   "h": 4,   "u": 1,   "ok": |
| valid | 006593_jpg.rf.92d0c81fc4f825c44823450dd4853910.jpg | 0 | 1 | json {"p": 14, "h": 13, "u": 1, "u": false}  |
| valid | 006707_jpg.rf.6e5b559c5967525c14d49719c4b05b5d.jpg | 0 | 1 | json {"p":3,"h":1,"h":2,"ok":false}  |
| valid | 006819_jpg.rf.bd7ca946ee8803a40ca4705613d86d57.jpg | 0 | 2 | json {"p": 5, "h": 4, "ok": false}  |
| valid | 006828_jpg.rf.b7e6ec32b85a0cfe956811a7bf64bac9.jpg | 0 | 2 | {"p": 8, "h": 7, "u": 1, "ok": false} |
| valid | 006847_jpg.rf.5ef42c50197c0176f7e882909e40a884.jpg | 0 | 2 | json {"p":3,"h":1,"u":2,"ok":false}  |
| valid | 006864_jpg.rf.8f9bf9924e05a4f33c0636e67802ef68.jpg | 0 | 4 | json {"p":10,"h":9,"u":1,"ok":false}  |
