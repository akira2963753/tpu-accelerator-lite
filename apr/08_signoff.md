# Sign-off
Sign-off 是交出去之前的最後檢查。前面 ICC2 裡的檢查都是用簡化過的規則，這裡改用完整的規則和獨立的工具，從四個方向確認 :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/signoff_dark.svg">
  <img src="figs/signoff.svg" alt="Sign-off checks and their input files">
</picture>

| 檢查 | 工具 | 這次的結果 |
| :--- | :--- | :--- |
| STA (含 dummy) | ICC2 | Setup, hold 都是 0 條 |
| DRC | ICV | CLEAN，2,334 條規則 |
| Antenna | ICV | CLEAN |
| LVS | ICV | 元件和接線全部對上，剩 well 的接腳，見 III |
| Post-sim | VCS | 1 GHz，28 / 28 通過 |

STA 在 [07_dummy_fill.md](07_dummy_fill.md) 已經做完，下面從輸出檔案開始。

## I. 輸出 Netlist 與 SDF
```tcl
source ./script/08_outputfile.tcl
```
```tcl
write_verilog -exclude {empty_modules feedthrough_cells physical_only_cells flip_chip_pad_cells pg_objects} CHIP_pr.v

write_verilog -exclude {empty_modules feedthrough_cells flip_chip_pad_cells physical_only_cells} -force_reference {PVDD*} CHIP_pr_lvs.v

write_sdf CHIP_pr.sdf
```

| 檔案 | 給誰用 | 差別 |
| :--- | :--- | :--- |
| `CHIP_pr.v` | Post-sim | 排除 `pg_objects`，**沒有電源腳**。Verilog model 沒有電源腳，留著會編譯失敗 |
| `CHIP_pr_lvs.v` | LVS | **有電源腳**，因為要檢查電源有沒有接對 |
| `CHIP_pr.sdf` | Post-sim | 每個 cell 和每條線的延遲 |

> [!WARNING]
> 要在**讀回 dummy、timing 也過了**的 block 上輸出，SDF 才會包含 dummy 的影響。之後只要再改過設計，三個檔案都要重新輸出。

## II. DRC 與 Antenna
```bash
tcsh
sh script/10_fill_drc.sh drc CHIP_F3.gds 3
```
兩個檢查會同時跑，結果分別在 `icv/d3` 和 `icv/a3`，看 `CHIP.RESULTS` 最後面，兩個都要是 **CLEAN**。

- **DRC** (Design Rule Check) : 線寬、間距、密度等等能不能製造。
- **Antenna** : 05 用的是 ICC2 的規則，這裡用工廠的完整規則再查一次。

有錯的時候，先看是哪一種 :

| 規則 | 是什麼 | 回到哪裡修 |
| :--- | :--- | :--- |
| 密度類 (約 17 萬個) | 還沒補 dummy，或拿錯 GDS | 07 |
| `M7.EN.31`, `VIA*.EN.31` | Via 旁邊的金屬包得不夠 | 06 的 `signoff_fix.tcl` |
| `AP.S.1`, `G.2` | Bump 旁邊的 AP 間距 | 04 `pg_bump.tcl`, 05 `bump_power_pad.tcl` |
| `PO.A.4`, `PO.S.25` | IO corner 旁邊的 poly | 07 的 `fix_feol.py` |
| `CB2_FC.S.1` | Bump 太近 | 02，要**從頭重做** |

> [!NOTE]
> ICC2 一直報的 66,560 個 M4 間距，ICV 一個都沒有報，可以確定是 ICC2 誤報。

## III. LVS
```bash
sh script/09_lvs.sh CHIP_F3.gds
```
LVS (Layout Versus Schematic) 檢查版圖畫出來的電路和 netlist 是不是同一個。ICV 會從 GDS 抽出元件和接線，跟 `CHIP_pr_lvs.v` 比對。

ADFP 給的 StdCell, IO, SRAM 的 GDS 只有接腳，**沒有電晶體**，直接比會抽出 0 個元件，全部不符。所以要把這些 cell 當成**黑盒子**，只比 cell 和 cell 之間的接線。腳本分四步 :

| 步驟 | 做什麼 | 目錄 |
| :---: | :--- | :--- |
| 1 | 用 `icv_nettran` 把 Verilog 和 SPICE 轉成 ICV 的 netlist | `icv/lvs3` |
| 2 | 先跑一次不設黑盒子的，**一定會失敗**，目的是從報告拿到 cell 的清單 | `icv/lvs` |
| 3 | 用清單設黑盒子，正式比對 | `icv/lvs3` |
| 4 | 拿掉 `VPP`, `VBB`, `PUDELAY` 再比一次，確認沒有其他錯誤 | `icv/lvs4` |

### 結果

| 項目 | `lvs3` | `lvs4` |
| :--- | :---: | :---: |
| 元件 (453,358) | 全部對上 | 全部對上 |
| 接線 (480,542) | 全部對上 | 全部對上 |
| 對外接腳 (29) | 全部對上 | 全部對上 |
| 總結 | **FAIL** | **PASS** |

`lvs3` 的 FAIL 只來自這三種接腳，netlist 裡有，但是版圖認不到 :

| 接腳 | 有幾種 cell | 原因 |
| :--- | :---: | :--- |
| `VPP`, `VBB` | 691 | Standard cell 的 well 接腳 |
| `PUDELAY` | 1 | SRAM 的腳，設計裡本來就沒有接 |

> [!WARNING]
> **不能只說 LVS PASS**
>
> `lvs4` 是手動拿掉三種接腳才過的，要跟 `lvs3` 一起看。這次的 LVS **沒有檢查到** cell 內部，也沒有檢查到 well 有沒有接好。

### 容易出錯的地方

| 做錯的操作 | 結果 | 正確做法 |
| :--- | :--- | :--- |
| 沒有刪掉 netlist 裡的 `supply1 VDDPST` | `VDDPST` 被併進 `VDD`，多 1 條 open | 腳本會先刪掉。`grep -c` 印出來要是 36 (pad 數) |
| 黑盒子清單是空的 | ICV 照跑，只印一行 warning | 看 `wc -l`，要約 700 行 |
| 目錄裡沒有 `unit.cdl`, `DFM/` | 規則檔找不到檔案 | 腳本會自動建連結 |

## IV. Post-sim
```bash
cd ../05_POST
./05_run
```
用 APR 後的 netlist 加上真實延遲，跑跟 RTL 一樣的測試。`05_run` 等於 gate-sim 再加上 `+define+POST`，會有這些差別 :

| | Gate-sim (`03_run`) | Post-sim (`05_run`) |
| :--- | :--- | :--- |
| Netlist | `CHIP_syn.v` | `CHIP_pr.v` |
| SDF | `CHIP_syn.sdf` | `CHIP_pr.sdf` |
| Clock | 10 ns | **1 ns** |

1 GHz 的時候，pad 和 clock tree 的延遲佔一個 cycle 的一大半，testbench 也要跟著改 : host 不能在負緣看到 `host_ready` 就馬上送，要等到**每個 cycle 結束**才看。

> [!WARNING]
> **Post-sim 過了不代表 timing 沒有問題**
>
> 這次在 server 上編譯時帶了 `+no_tchk_msg +no_notifier`，setup / hold 違反不會顯示，FF 也不會變成 X。28 筆通過只代表**加上真實延遲之後功能是對的**，setup / hold 有沒有過要看 STA。

## V. 最後的檔案

| 檔案 | 內容 |
| :--- | :--- |
| **`CHIP_F3.gds`** | 最終版的版圖，含 dummy |
| `CHIP3.gds` | 同一個設計，還沒補 dummy |
| `CHIP_pr.v`, `CHIP_pr_lvs.v`, `CHIP_pr.sdf` | 給 post-sim 和 LVS |
| Library `CHIP`，block `fill3` | ICC2 的最終版 |

還沒做完，或是要記得的事 :
- 21 條 tie cell 的線超過 max capacitance。它們是固定的 0 和 1，不影響 timing。
- 1 個 SRAM 的 clock 腳 transition 超過 0.10 ns 不到 5 ps。
- 6 顆 bump 沒有接線，都在最外側，下面沒有 M11。
- `CHIP_pr.sdf` 是用第 2 次的 dummy 算的，跟最終版的 slack 差不到 0.1 ps，沒有重寫。
- IR drop 是在 06 量的，後面的 ECO 之後沒有重跑。
- Post-sim 只跑了 maximum，hold 目前只有 STA 檢查過。
- LVS 的 `VPP`, `VBB` 能不能接受，要跟助教確認。
