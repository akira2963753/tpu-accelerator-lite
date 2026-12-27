# Sign-off
Sign-off 是交出去之前的最後檢查。前面 ICC2 裡的檢查用的是簡化過的規則，而且是**同一個工具檢查自己畫的東西**。這裡改用工廠完整的規則和獨立的工具，從不同的方向確認 :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/signoff_dark.svg">
  <img src="figs/signoff.svg" alt="Sign-off checks and their input files">
</picture>

| 檢查 | 回答什麼問題 |
| :--- | :--- |
| STA | 每條路徑的 setup 和 hold 有沒有過 |
| DRC | 做不做得出來 |
| Antenna | 製造過程中會不會壞 |
| LVS | 畫出來的跟設計的是不是同一個電路 |
| Post-sim | 加上真實延遲之後，功能對不對 |

每一項看的東西都不一樣，**一個過了不代表另一個會過**。

> **以 TPU 為例**
>
> | 檢查 | 工具 | 結果 |
> | :--- | :--- | :--- |
> | STA (含 dummy) | ICC2 | Setup, hold 都是 0 條 |
> | DRC | ICV | CLEAN，2,334 條規則 |
> | Antenna | ICV | CLEAN |
> | LVS | ICV | 元件和接線全部對上，剩 well 的接腳，見附錄 |
> | Post-sim | VCS | 1 GHz，28 / 28 通過 |

## I. 輸出 Netlist 與 SDF
APR 加了很多 buffer、換了很多 cell，已經跟合成的 netlist 不一樣，所以後面的檢查都要用 APR 輸出的 :
```tcl
write_verilog -exclude { ... pg_objects } <給模擬的 .v>
write_verilog -exclude { ... } <給 LVS 的 .v>
write_sdf <.sdf>
```

| 檔案 | 給誰用 | 差別 |
| :--- | :--- | :--- |
| Netlist (模擬) | Post-sim | **沒有電源腳**。Verilog model 通常沒有電源腳，留著會編譯失敗 |
| Netlist (LVS) | LVS | **有電源腳**，因為要檢查電源有沒有接對 |
| SDF | Post-sim | 每個 cell 和每條線的延遲 |

> [!WARNING]
> 要在**讀回 dummy、timing 也過了**的 block 上輸出，SDF 才會包含 dummy 的影響。之後只要再改過設計，三個檔案都要重新輸出。

## II. DRC 與 Antenna
```bash
icv -i <含 dummy 的 .gds> -f GDSII -c <top cell> <DRC 規則檔>
icv -i <含 dummy 的 .gds> -f GDSII -c <top cell> <Antenna 規則檔>
```
- **DRC** (Design Rule Check) : 線寬、間距、密度等等能不能製造。
- **Antenna** : 繞線時用的是 ICC2 的規則，這裡用工廠的完整規則再查一次。

結果看 `<top cell>.RESULTS` 的最後面，兩個都要是 **CLEAN**。有錯的時候，先分辨是哪一類，才知道要回到哪裡 :

| 類型 | 代表什麼 | 回到哪裡修 |
| :--- | :--- | :--- |
| 密度，數量非常多 | 還沒補 dummy，或拿錯 GDS | 07 |
| Via enclosure、金屬間距 | Router 沒看到的規則 | 05 的 ECO 或 06 的 `signoff_fix_drc` |
| 只在 macro 或 IO 旁邊 | Dummy 或電源線離它太近 | 07 或 02 |
| Bump 間距 | Pitch 算錯 | 02，要**從頭重做** |

## III. LVS
LVS (Layout Versus Schematic) 從 GDS 的圖形反推出電路，再跟 netlist 比對 :

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/lvs_flow_dark.svg">
  <img src="figs/lvs_flow.svg" alt="LVS compares two netlists">
</picture>

- **Layout 這邊** : OD 和 poly 重疊的地方就是電晶體，金屬連在一起的就是同一條 net。
- **Source 這邊** : Verilog 只寫了 cell 怎麼接，cell 裡面的電晶體要從 IP 的 SPICE 檔來。兩個先轉成同一種格式。

比對的項目有三個 : 元件、接線、對外的接腳，全部對上才是 PASS。常見的錯誤 :

| 錯誤 | 通常的原因 |
| :--- | :--- |
| Short | 兩條 net 的金屬碰在一起 |
| Open | 同一條 net 斷成兩段，常常是少了 via |
| 接腳對不上 | Bump 或 pad 的文字標籤沒有放、放錯 layer |
| 電源對不上 | Netlist 沒有輸出電源腳，或兩組電源被合併成一組 |

### Black Box
有時候拿不到 cell 內部的電路，可以把它設成**黑盒子**，只比對 cell 和 cell 之間的接線，不看裡面。

> [!WARNING]
> 用了黑盒子的 PASS 是**有條件的** : cell 內部沒有檢查到。報告結果時一定要一起說明。

> **以 TPU 為例**
>
> ADFP 的 StdCell, IO, SRAM 的 GDS 和 SPICE 都只有接腳，**沒有電晶體**，直接比會抽出 0 個元件。所以約 700 種 cell 全部設成黑盒子，453,358 個元件、480,542 條 net、29 個接腳都對上。

## IV. Post-sim
用 APR 後的 netlist 加上 SDF 的真實延遲，跑跟 RTL 一樣的測試 :

| 模擬 | Netlist | 延遲 |
| :--- | :--- | :--- |
| RTL sim | RTL | 沒有 |
| Gate-sim | 合成後 | 估計的 |
| Post-sim | APR 後 | **真實的線和 clock tree** |

已經有 STA 了，為什麼還要跑？因為 STA 只檢查**有約束的路徑**，而且相信你給的約束是對的。約束寫錯、false path 設錯、reset 的順序有問題，STA 可能完全不會報錯，模擬比較容易發現。反過來，模擬只跑得到測試有走到的路徑，所以**兩個不能互相取代**。

頻率很高的時候，pad 和 clock tree 的延遲會佔掉一個 cycle 的一大半。Testbench 如果假設訊號馬上會變，就會抓到錯的值，要改成在適當的時間點才看。

> [!WARNING]
> **先確認 timing check 有沒有打開**
>
> VCS 的 `+no_notifier` 會讓 setup / hold 違反時 FF 不變成 X，`+no_tchk_msg` 會把訊息關掉。編譯時有這兩個選項的話，post-sim 通過只代表功能正確，**不代表 timing 沒有問題**。

> **以 TPU 為例**
>
> Clock 從 gate-sim 的 10 ns 改成 1 ns。Host 不能在負緣看到 `host_ready` 就馬上送，要等到每個 cycle 結束才看。在 server 上編譯時帶了上面那兩個選項，所以 setup / hold 有沒有過要看 STA。

## 附錄 : TPU 專案紀錄
### 完整的指令
```tcl
# ICC2
source ./script/08_outputfile.tcl
```
```bash
# Terminal，要先進 tcsh
sh script/10_fill_drc.sh drc CHIP_F3.gds 3      # DRC 在 icv/d3，antenna 在 icv/a3
sh script/09_lvs.sh CHIP_F3.gds
cd ../05_POST
./05_run
```

### 輸出 Netlist 的選項
```tcl
write_verilog -exclude {empty_modules feedthrough_cells physical_only_cells flip_chip_pad_cells pg_objects} CHIP_pr.v

write_verilog -exclude {empty_modules feedthrough_cells flip_chip_pad_cells physical_only_cells} -force_reference {PVDD*} CHIP_pr_lvs.v

write_sdf CHIP_pr.sdf
```

### DRC 遇過的規則

| 規則 | 是什麼 | 在哪裡修 |
| :--- | :--- | :--- |
| `M7.EN.31`, `VIA*.EN.31` | Via 旁邊的金屬包得不夠 | 06 的 `signoff_fix.tcl` |
| `AP.S.1`, `G.2` | Bump 旁邊的 AP 間距 | 04 `pg_bump.tcl`, 05 `bump_power_pad.tcl` |
| `PO.A.4`, `PO.S.25` | IO corner 旁邊的 poly | 07 的 `fix_feol.py` |
| `CB2_FC.S.1` | Bump 太近 | 02，要從頭重做 |

ICC2 一直報的 66,560 個 M4 間距，ICV 一個都沒有報，可以確定是 ICC2 誤報。

### LVS 的步驟 (`09_lvs.sh`)

| 步驟 | 做什麼 | 目錄 |
| :---: | :--- | :--- |
| 1 | 用 `icv_nettran` 把 Verilog 和 SPICE 轉成 ICV 的 netlist | `icv/lvs3` |
| 2 | 先跑一次不設黑盒子的，**一定會失敗**，目的是從報告拿到 cell 的清單 | `icv/lvs` |
| 3 | 用清單設黑盒子，正式比對 | `icv/lvs3` |
| 4 | 拿掉 `VPP`, `VBB`, `PUDELAY` 再比一次，確認沒有其他錯誤 | `icv/lvs4` |

第 3 步是 **FAIL**，第 4 步是 **PASS**，元件、接線、接腳兩次都全部對上。FAIL 只來自這三種接腳，netlist 裡有，但是版圖認不到 :

| 接腳 | 有幾種 cell | 原因 |
| :--- | :---: | :--- |
| `VPP`, `VBB` | 691 | Standard cell 的 well 接腳 |
| `PUDELAY` | 1 | SRAM 的腳，設計裡本來就沒有接 |

> [!WARNING]
> **不能只說 LVS PASS。** 第 4 步是手動拿掉三種接腳才過的，要跟第 3 步一起看。這次的 LVS 沒有檢查到 cell 內部，也沒有檢查到 well 有沒有接好。

容易出錯的地方 :

| 做錯的操作 | 結果 | 正確做法 |
| :--- | :--- | :--- |
| 沒有刪掉 netlist 裡的 `supply1 VDDPST` | `VDDPST` 被併進 `VDD`，多 1 條 open | 腳本會先刪掉。`grep -c` 印出來要是 36 (pad 數) |
| 黑盒子清單是空的 | ICV 照跑，只印一行 warning | 看 `wc -l`，要約 700 行 |
| 目錄裡沒有 `unit.cdl`, `DFM/` | 規則檔找不到檔案 | 腳本會自動建連結 |

### 最後的檔案

| 檔案 | 內容 |
| :--- | :--- |
| **`CHIP_F3.gds`** | 最終版的版圖，含 dummy |
| `CHIP3.gds` | 同一個設計，還沒補 dummy |
| `CHIP_pr.v`, `CHIP_pr_lvs.v`, `CHIP_pr.sdf` | 給 post-sim 和 LVS |
| Library `CHIP`，block `fill3` | ICC2 的最終版 |

### 還沒做完的事
- STA 是用 ICC2 自己算的，沒有另外用 PrimeTime 確認。
- 只看了兩個 corner，沒有看低溫的慢 corner。
- 21 條 tie cell 的線超過 max capacitance。它們是固定的 0 和 1，不影響 timing。
- 1 個 SRAM 的 clock 腳 transition 超過 0.10 ns 不到 5 ps。
- 6 顆 bump 沒有接線，都在最外側，下面沒有 M11。
- `CHIP_pr.sdf` 是用第 2 次的 dummy 算的，跟最終版的 slack 差不到 0.1 ps，沒有重寫。
- IR drop 是在 06 量的，後面的 ECO 之後沒有重跑，也沒有讀入 SAIF 或看功耗最差的 corner。
- Post-sim 只跑了 maximum，hold 目前只有 STA 檢查過。
- LVS 的 `VPP`, `VBB` 能不能接受，要跟助教確認。
