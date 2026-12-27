# 背景知識
這份筆記從合成完的 netlist 開始，一路做到可以交給工廠的 GDS。使用的工具是 Synopsys IC Compiler II (ICC2)，製程是 16 nm FinFET。

這一篇先把後面每一章都會用到的觀念講一次，之後遇到就用連結帶過。已經熟悉的可以直接跳到 [00_prepare.md](00_prepare.md)，看到不懂的名詞再回來查。

## 怎麼讀這份筆記

| 章節 | 內容 |
| :--- | :--- |
| [00_prepare.md](00_prepare.md) | 整個流程、要準備的檔案 |
| [01_design_setup.md](01_design_setup.md) | 建立 library，把設計和約束讀進來 |
| [02_design_planning.md](02_design_planning.md) | Floorplan、macro 擺放、電源網路 |
| [03_placement.md](03_placement.md) | 擺 standard cell |
| [04_cts.md](04_cts.md) | 長 clock tree |
| [05_route.md](05_route.md) | 繞線與手動 ECO |
| [06_dfm.md](06_dfm.md) | Filler、製造前的檢查 |
| [07_dummy_fill.md](07_dummy_fill.md) | 輸出 GDS、補 dummy metal |
| [08_signoff.md](08_signoff.md) | DRC、LVS、post-sim |

內文只寫**任何專案都適用**的觀念和做法，指令裡的 `<...>` 要換成自己的值。實際的數字都放在這樣的框裡，跳過也不影響閱讀 :

> **以 TPU 為例**
>
> 我們的例子是一顆 32 × 32 的 weight-stationary TPU，用 TSMC 的教學製程 ADFP 16 nm，目標 1 GHz。裡面有 160 顆 SRAM、約 43 萬個 instance，封裝用 flip chip。

更細的紀錄 (檔案路徑、踩過的坑、每一版的結果) 放在每一篇最後的「附錄 : TPU 專案紀錄」。

## I. 晶片裡有什麼

| 元件 | 說明 |
| :--- | :--- |
| Standard cell | 基本的邏輯閘和 FF，高度都一樣，可以一排一排擺 |
| Macro | 已經做好的大區塊，最常見的是 SRAM，內部不能改 |
| IO pad | 晶片跟外面溝通的電路，負責電壓轉換和 ESD 保護 |
| Bump | Flip chip 的接點，一顆一顆分布在整個晶片表面 |

- **Site** : 擺放 standard cell 的最小格子。
- **Row** : 很多個 site 排成一排，standard cell 只能擺在 row 上。
- **Track** : 金屬線可以走的軌道，每一層有固定的間距和方向。
- **Metal layer** : 從 M1 往上疊，越下層越細，用來接附近的 cell；越上層越粗、電阻越小，用來走長距離和電源。
- **Via** : 連接上下兩層金屬的洞。

### 常見的檔案

| 檔案 | 內容 |
| :--- | :--- |
| `.v` | 合成後的 netlist，有哪些 cell、怎麼接 |
| `.sdc` | Timing 約束，例如 clock 週期 |
| `.upf` | 有哪些電源、誰接到誰 |
| `.db` | Cell 的 timing 和 power，每個 corner 一份 |
| `.lef` | Cell 的外框和 pin 位置 |
| `.ndm` | ICC2 用的 library，把上面兩種合在一起 |
| `.tf` | Technology file，定義每一層金屬的規則 |
| `.nxtgrd`, TLU+ | 每一層金屬的電阻和電容 |
| `.gds` | 最後的版圖，交給工廠 |

## II. Setup 與 Hold
**STA** (Static Timing Analysis) 不跑模擬，而是把每一條路徑的延遲加起來，檢查資料到達的時間對不對。路徑的起點是 FF 的 clock 腳或 input port，終點是下一顆 FF 的資料腳或 output port，SRAM 也算是 FF 這一類。每條路徑都要通過兩個檢查 :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/setup_hold_dark.svg">
  <img src="figs/setup_hold.svg" alt="Setup and hold checks">
</picture>

- **Setup** : 資料要在**下一個** clock edge 之前到，不能太慢。
- **Hold** : 資料不能在**同一個** edge 之後太快就變掉，不然會蓋掉前一筆。

**Slack** 是剩下的餘裕，正的代表通過，負的代表違反 :
```
setup slack = (T + capture latency - setup - uncertainty) - (launch latency + 最長的資料延遲)
hold  slack = (launch latency + 最短的資料延遲) - (capture latency + hold + uncertainty)
```
舉個例子，T = 1.00、兩邊的 clock latency 都是 0.30、setup 0.05、uncertainty 0.10、資料延遲 0.80，那麼 setup slack = (1.00 + 0.30 - 0.05 - 0.10) - (0.30 + 0.80) = **+0.05 ns**，通過。

注意 hold 的公式裡**沒有 T**，所以放慢 clock 救得了 setup，救不了 hold。Hold 有違反的晶片，降頻也不會動。

| | Setup 違反 | Hold 違反 |
| :--- | :--- | :--- |
| 問題 | 資料太慢 | 資料太快 |
| 怎麼修 | 換更快的 cell、加 buffer 切長線、切 pipeline | 在資料路徑上加 delay cell 或 buffer |
| 什麼時候修 | 從 placement 就開始 | CTS 之後才修，因為要先知道真的 clock 延遲 |

報告裡常看到的名詞 :
- **WNS** (Worst Negative Slack) : 最差的那條路徑差多少。
- **TNS** (Total Negative Slack) : 所有違反加起來。WNS 小但 TNS 很大，代表很多條都差一點點。
- **Path group** : 把路徑分組，每一組分開最佳化。IO 的路徑通常會自己一組，免得它太差，讓工具不去管裡面的路徑。

## III. Corner、Mode、Scenario
同一顆 cell 在不同條件下，速度會差很多 :

| 因素 | 慢 | 快 |
| :--- | :---: | :---: |
| Process (製程偏移) | ss | ff |
| Voltage | 低 | 高 |
| Temperature | 高溫 | 低溫 |
| 線的 RC | worst | best |

- **Corner** : 一組 PVT 加上 RC 條件。
- **Mode** : 晶片的工作模式，例如正常運作、測試模式，每個 mode 有自己的約束。
- **Scenario** : 一個 mode 配一個 corner。工具會同時看所有的 scenario，這就是 **MCMM** (Multi-Corner Multi-Mode)。

Setup 怕慢，所以至少要在最慢的 corner 檢查；hold 怕快，至少要在最快的 corner 檢查。

> [!NOTE]
> **真的要下線的晶片，會看更多 corner**
>
> - **Setup** : 電壓很低的時候，低溫反而可能比高溫慢，叫做 **temperature inversion**，所以低溫的慢 corner 也要看。
> - **Hold** : 它是資料和 clock 在比快，每個 corner 的 skew 都不一樣，所以慢的 corner 也可能有 hold 違反，RC 也要 worst 和 best 都看。
> - **功耗** : 最差的是 ff、高電壓、高溫，跟 setup、hold 的 corner 都不同。

> **以 TPU 為例**
>
> 只設了兩個 scenario，做教學夠用，但比真正下線要看的少很多 :
>
> | | `Mfunc:max` | `Mfunc:min` |
> | :--- | :---: | :---: |
> | 看什麼 | Setup | Hold |
> | PVT | ss, 0.72 V, 125 °C | ff, 0.88 V, -40 °C |
> | RC | `rcworst` | `rcbest` |

## IV. OCV、Derate、CRPR
Corner 假設整顆晶片都一樣快，但實際上同一顆晶片的不同位置也會有快有慢，這叫 **OCV** (On-Chip Variation)。

最簡單的做法是用 **derate** 把其中一邊算得悲觀一點。例如 setup 怕資料晚到、clock 早到，就把 capture clock 的延遲乘 0.95；hold 相反，把 capture clock 乘 1.05。

這樣會產生一個問題 : 兩顆 FF 的 clock 前半段常常走**同一條路**，同一顆 buffer 不可能同時又快又慢。**CRPR** (Clock Reconvergence Pessimism Removal) 就是把共同路徑上多扣的部分加回來。例如共同的那段是 0.20 ns，capture 那邊用 0.95 算，就多扣了 0.01 ns，打開 CRPR 會還回來。

## V. Clock 的四個名詞

| 名詞 | 意思 |
| :--- | :--- |
| Latency | Clock 從源頭走到 FF 要多久 |
| Skew | 兩顆 FF 的 latency 差多少 |
| Jitter | Clock 本身的週期每次都有一點不一樣 |
| Uncertainty | 約束裡預留的時間，用來涵蓋還不知道的東西 |

CTS 之前還沒有 clock tree，工具把 clock 當成 **ideal**，好像同時到達每一顆 FF。CTS 之後才有真的延遲 :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/clock_skew_dark.svg">
  <img src="figs/clock_skew.svg" alt="Ideal clock and real clock tree">
</picture>

所以 uncertainty 要跟著階段調整。越前面不知道的東西越多，要留越多 :

| 階段 | Uncertainty 要涵蓋 |
| :--- | :--- |
| 合成 | Jitter、skew、還沒算到的線延遲 |
| Placement | Jitter、skew、之後的 crosstalk |
| CTS 之後 | Jitter 和一點餘裕。Skew 已經是真的算出來的，**再留一份就重複扣了** |

## VI. 線的延遲與 Crosstalk
在先進製程，長線的延遲常常比 cell 還大。一條沒有 buffer 的線，電阻和電容都跟長度成正比，所以延遲大約跟**長度的平方**成正比。中間插 buffer 切成幾段，總延遲反而會變小。

兩條線靠得很近時，中間會有耦合電容。旁邊的線 (aggressor) 在切換時，會影響自己這條 (victim)，這就是 **crosstalk** :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/crosstalk_dark.svg">
  <img src="figs/crosstalk.svg" alt="Crosstalk slows down a victim net">
</picture>

- 兩條**往相反方向**切換 : victim 變慢，傷害 setup。
- 兩條**往同方向**切換 : victim 變快，傷害 hold。

上面說的是資料的線。如果被影響的是終點 FF 的 clock，結果會相反。

Crosstalk 要等線真的畫出來才算得準，所以繞完線之後 timing 通常會突然變差。前面的階段要先多留一點，就是為了這個。

## VII. Cell 的大小與 VT
同一種邏輯閘會有很多版本，修 timing 大部分就是在換這些版本 :

| | 選擇 | 換成更快的代價 |
| :--- | :--- | :--- |
| Drive strength | D1, D2, D4, D8 ... | 面積變大，前一級的負載也變大 |
| VT (臨界電壓) | HVT → SVT → LVT，越來越快 | Leakage 變大 |

換 VT 通常不會改變 cell 的外框和 pin 位置，**擺放和繞線都不用動**，所以越到後期越常用這一招。

Library 對每顆 cell 還有兩個電氣上的限制，超過的話 timing 的數字就不可信 :
- **Max transition** : 訊號的上升或下降不能太慢。
- **Max capacitance** : 一顆 cell 不能推太大的負載。

> **以 TPU 為例**
>
> Cell 名稱就看得出版本。`BUFFD8BWP16P90LVT` 是 : buffer、drive strength 8、16 nm 通道、gate pitch 90 nm、LVT。名稱後面沒有 `LVT` 的就是 SVT。

## VIII. 功耗、IR Drop、EM
- **Dynamic power** : 電路切換時消耗的，跟頻率成正比、跟電壓的平方成正比。
- **Leakage power** : 不動也會漏的電，溫度越高漏越多。
- **IR drop** : 電流流過電源線的電阻時掉的電壓。Cell 拿到的電壓變低就會變慢，掉太多會讓原本過的 timing 不過。
- **EM** (Electromigration) : 電流密度太大，時間久了會把金屬原子推走，線就斷掉。

IR drop 分兩種 : **static** 用平均電流算，看電源網路本身夠不夠；**dynamic** 看很多 cell 同時切換的瞬間。常見的目標是 static 在電壓的 5% 以內、dynamic 在 10% 以內，實際以製程和專案的要求為準。

## IX. 製造與驗證

| 名詞 | 意思 | 在哪一篇 |
| :--- | :--- | :--- |
| DRC | Design Rule Check，線寬、間距等能不能製造 | [05](05_route.md), [08](08_signoff.md) |
| Antenna | 製造時金屬累積電荷，打壞 gate | [05](05_route.md) |
| Density | 每一層金屬要有最低密度，不夠就補 dummy | [07](07_dummy_fill.md) |
| LVS | Layout Versus Schematic，版圖跟 netlist 是不是同一個電路 | [08](08_signoff.md) |
| ECO | Engineering Change Order，後期只改一小部分，不全部重跑 | [05](05_route.md), [07](07_dummy_fill.md) |
| Sign-off | 用完整的規則和獨立的工具做最後確認 | [08](08_signoff.md) |

## 參考資料
- Crosstalk : [Crosstalk delay](https://blogs.cuit.columbia.edu/p/crosstalk_delay/)
- Antenna : [Wikipedia, Antenna effect](https://en.wikipedia.org/wiki/Antenna_effect)
- CMP 與 dummy : [CMP Fill Synthesis: A Survey of Recent Studies](https://vlsicad.ucsd.edu/Publications/Journals/j84.pdf)
- IR drop 與 EM : [Power Analysis, PD Blog](https://vlsi-praveen.github.io/pd-blog/09_Power_Analysis.html)
