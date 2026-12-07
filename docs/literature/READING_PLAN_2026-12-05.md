# 精讀文獻計畫（2026-12-05）

目的：讀完後由我自己決定 M1-05 Ridge+ 的定義、E2／E3 的新穎性主張，以及 M3 亮點 A／B 是否保留。
第 1–5 篇讀完即可做上述決定；第 6–8 篇可等 M2 E1 結果出來再讀。

## 閱讀順序

| 順序 | 狀態 | 論文 | 讀的重點 | PDF 路徑 |
|---|---|---|---|---|
| 1 | [ ] | LIBMixer（Lee, Jang, Lee, Kang, ASP-DAC 2025） | 重讀 §4.1.3 Ridge／Ridge+ 定義（決定 M1-05） | `docs/literature/pdf/reading_list/01_2025_Lee_LIBMixer_ASPDAC.pdf`；投影片 `docs/literature/pdf/2025_Lee_LIBMixer_ASPDAC_slides.pdf` |
| 2 | [ ] | Deep-learning cell-delay modeling for STA（Raslan & Ismail, *Ain Shams Eng. J.* 14 (2023) 101828） | 直接在 (slew, load) 上取代 LUT；如何和 LUT 比、如何報誤差 | `docs/literature/pdf/reading_list/02_2023_Raslan_DLCellDelaySTA.pdf` |
| 3 | [ ] | Cell library characterization using ML for DTCO（Klemme et al., ICCAD 2020） | ML library characterization 代表作；PRR 基準出處 | `docs/literature/pdf/reading_list/03_2020_Klemme_CellLibCharML_DTCO.pdf` |
| 4 | [ ] | Knowledge transferring framework for cell library characterization（Tang et al., *Microelectronics J.* 156 (2025) 106542） | 跨 arc 遷移（PRED）；Ridge+ 選高次 PRR 或 PRR+PRED | `docs/literature/pdf/reading_list/04_2025_Tang_KnowledgeTransferLibChar.pdf` |
| 5 | [ ] | ML for on-the-fly reliability-aware cell library characterization（Klemme & Amrouch, TCAS-I 68 (2021)） | 未見條件如何處理 | `docs/literature/pdf/reading_list/05_2021_Klemme_MLReliabilityAwareCellLib.pdf` |
| 6 | [ ] | Aadam（Ebrahimipour et al., ICCAD 2020） | FFNN 當 cell delay model 的前例；對照 ANN 架構 | `docs/literature/pdf/reading_list/06_2020_Ebrahimipour_Aadam.pdf` |
| 7 | [ ] | GNN cell library characterization（Ma et al., arXiv 2023） | 電晶體級建圖、泛化到未見 cell；對照 E3 | `docs/literature/pdf/reading_list/07_2023_Ma_GNN_CellLibCharacterization_arXiv.pdf` |
| 8 | [ ] | CCS characterization based on GPR and active learning（Bai et al., MLCAD 2024） | GP 的不確定性；對照 M3 亮點 B | `docs/literature/pdf/reading_list/08_2024_Bai_MLCAD2024_10740261.pdf` |

備註：
- 所有 PDF 都放在筆電的 `docs/literature/pdf/`，但該資料夾被 `.gitignore` 排除（版權），不會上 GitHub；另一台電腦需自行下載。
- Klemme & Amrouch 2022（TCAS-I 69, "Efficient learning strategies…"，Tang 2025 的 PRR 出處之一）尚未下載；若能從學校取得，排在第 5 篇之後。
- ASAP7 原始論文（Clark et al., *Microelectronics J.* 53 (2016)）在 `docs/literature/pdf/2016_Clark_ASAP7.pdf`，只需讀第 6 節（四種 VT 的物理差異）。

## 待讀完後決定的事

1. M1-05 Ridge+ 定義：(a) PRR degree 2–5 搜尋，或 (b) PRR + PRED（E2 用同 cell 的 reference VT 預測、E3 用相鄰 size 預測當額外特徵），或沿用 LIBMixer 的 reference residual。
2. E2（跨 VT）、E3（跨 size）的新穎性主張怎麼寫。
3. M3 亮點 A（單調約束）、亮點 B（conformal）是否保留、怎麼做。

## 每篇比較表（精讀時填）

| 論文 | 製程／資料 | 輸入特徵 | train/test 怎麼切 | 跨 VT／size／corner？ | 基準方法 | 誤差指標 | 主要結果 | 沒做到的事（我的機會） |
|---|---|---|---|---|---|---|---|---|
| 1 LIBMixer | | | | | | | | |
| 2 Raslan 2023 | | | | | | | | |
| 3 Klemme 2020 | | | | | | | | |
| 4 Tang 2025 | | | | | | | | |
| 5 Klemme 2021 | | | | | | | | |
| 6 Aadam | | | | | | | | |
| 7 Ma 2023 | | | | | | | | |
| 8 Bai 2024 | | | | | | | | |

## 我的論文主張（讀完前 5 篇後寫，3–5 句）

> 別人做了什麼：
>
> 缺什麼：
>
> 我要證明什麼：
