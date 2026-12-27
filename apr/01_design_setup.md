# 建立 Library
## I. 建立 Lib 與設定
這一步我們會使用指令來進行建立，原因是 IC Compiler II 的 GUI 中 ndm 沒辦法選取資料夾 (ndm是資料夾形式)，他只能夠選取檔案。
```tcl
create_lib CHIP -ref_libs {
    NDM/ADFP_stdIO_physical_only.ndm
    NDM/N16ADFP_StdCell.ndm
    NDM/N16ADFP_StdIO.ndm
    NDM/sram.ndm
} \
    -technology /usr/cad/ADFP/Executable_Package/Collaterals/Tech/APR/N16ADFP_APR_ICC2/N16ADFP_APR_ICC2_11M.10a.tf
```

當我們建立完 library 之後，每當我們讀入一個新的 Verilog 檔案，或是我們想要做存檔的時候，就會多新增一個 block 出來，讓我們能夠做版本控制。

> [!WARNING]
> 資料夾裡已經有 `CHIP` 這個 library 時，`create_lib` 會失敗。要重跑就先確認舊的不要了，再刪掉或換名字。

<p>
  <img src="figs/icc2_block_operations.png" alt="ICC2 block operations" width="49%">
  <img src="figs/icc2_library_commands.png" alt="ICC2 design library commands" width="49%">
</p>

以上是所有跟 library 相關的 commands，比較常用的是 `report_ref_libs` 可以用來查看我們設定的 ndm 是否都有匯入進來，如果我們有漏一些 ndm 沒有設定，也可以透過 `set_ref_libs` 來設定。

### Technology File
- 金屬堆疊層的結構 : 定義了 M1~Mn 的順序、方向（水平/垂直）、pitch、width、spacing ...... 等
- Via屬性 : 不同層間的 Via 類型、尺寸、電阻
- Layer Rule 屬性 : 每一層的電氣、幾何與設計規則（ex, wire width、spacing、area）
- Routing Rule : 各層支援 routing 的方向、preferred direction、wire class 等
- DRC Rule : 基礎的 DRC (Design Rule Check) 設定，如 minimum area、minimum enclosure
- Antenna rule : 定義金屬層在製程中會造成 antenna effect 的條件與限制
- Electromigration (EM) Rule : 限制電流密度、用於 IR drop / reliability 檢查

<img src="figs/tech_file_m1_layer.png" alt="M1 layer definition in the technology file" width="1000">

---
## II. 讀入 Verilog 檔

```tcl
read_verilog ./CHIP.v -top CHIP  ;# 就是合成後的 CHIP_syn.v
link_block  ;# 這個指令會自動執行，不打也無所謂
```
`link_block` 跟 DC 的 `link` 一樣，把 netlist 裡的每個 instance 對應到 library 的 cell。TPU 讀進來是 26 個 top port、約 43 萬個 instance。

### 讀入 UPF
```tcl
source ./CHIP.upf
# commit_upf
```
UPF 定義晶片有哪些電源，以及誰接到誰 :

| Supply | 用途 | 電壓 (slow / fast) |
| :---: | :---: | :---: |
| `VDD` | Core | 0.72 / 0.88 V |
| `VDDPST` | IO pad | 1.62 / 1.98 V |
| `VSS` | Ground | 0 V |

`commit_upf` 在這裡先不執行。

---
## III. 讀入 Table Look-Up Plus (TLU+)
Table Look-Up Plus 檔案裡面包含了每一層 Metal 以及 Via 的詳細 RC 參數，讓 EDA Tool 能夠通過查表快速計算出導線的 RC 延遲。
```tcl
read_parasitic_tech -tlup /usr/cad/ADFP/Executable_Package/Collaterals/Tech/RC/N16ADFP_STARRC/N16ADFP_STARRC_worst.nxtgrd -name rcworst

read_parasitic_tech -tlup /usr/cad/ADFP/Executable_Package/Collaterals/Tech/RC/N16ADFP_STARRC/N16ADFP_STARRC_best.nxtgrd -name rcbest

report_lib -parasitic_tech [current_lib]
```
這裡只是把 RC 檔讀進來並取名字，**哪個 corner 用哪一個**，是在 corner 檔裡用 `set_parasitic_parameters` 指定 :
```tcl
# CHIP.corner_max.tcl
set_parasitic_parameters -early_spec rcworst -late_spec rcworst

# CHIP.corner_min.tcl
set_parasitic_parameters -early_spec rcbest -late_spec rcbest
```

---
## IV. 設定 Site 與繞線方向
```tcl
set_attribute [get_site_defs unit] is_default true
set_attribute [get_site_defs unit] symmetry Y
set_attribute [get_layers {M1}] track_offset 0.045
set_attribute [get_layers {M1 M3 M5 M7 M9 M11}] routing_direction vertical
set_attribute [get_layers {M2 M4 M6 M8 M10 AP}] routing_direction horizontal
report_ignored_layers
```
- **Site** : standard cell 擺放的最小格子，之後 row 都由它組成。`symmetry Y` 表示 cell 可以左右翻轉。
- **`track_offset`** : M1 track 起點的偏移量，讓 track 對齊 cell 的 pin。
- **Routing direction** : 相鄰兩層要互相垂直，奇數層走直的、偶數層和 AP 走橫的。
- `report_ignored_layers` : 確認沒有哪一層被禁止繞線。

---
## V. 讀入 MCMM
```tcl
source -echo ./mcmm/CHIP.mcmm.tcl
```
Mode, corner, scenario 的內容在 [00_prepare.md](00_prepare.md) 的 IV。執行順序是**先載入 corner 檔，再讀 SDC**，所以 SDC 裡的 `set_operating_conditions` 一定要先拿掉，不然後讀的會蓋掉 corner 的溫度。

最後用 `set_scenario_status` 決定每個 scenario 負責什麼 :
```tcl
set_scenario_status {*:max*} -setup true -hold false -leakage_power true -dynamic_power true
set_scenario_status {*:min*} -setup false -hold true -leakage_power false -dynamic_power false
```

---
## VI. 檢查與存檔
```tcl
report_mode
report_pvt

save_block
save_block -as CHIP:design_setup.design
save_lib
```
`save_block` 把目前的 block 寫進硬碟，`save_block -as` 另存一份這個階段的備份，`save_lib` 再存整個 library。

跑完要看的東西 :

| 檢查 | 正常的結果 |
| :--- | :--- |
| log 裡的 `Error` | 沒有 |
| `report_ref_lib` | 4 個 library 都開啟 |
| `report_mode` | 兩個 scenario 都是 active |
| `report_pvt` 溫度 | max 都是 125，min 都是 -40，沒有混用 |
| `report_pvt` 電壓 | 26 顆訊號 pad 的 `VDDPST` 不符，**這裡是正常的**，02 的 `pns.tcl` 會修好 |

> [!WARNING]
> **VDDPST 的電壓會被清掉**
>
> 之後每次執行 `connect_pg_net`，IO 電壓都會不見，要重新設定 :
> ```tcl
> set_voltage 1.62 -corners max -object_list VDDPST
> set_voltage 1.98 -corners min -object_list VDDPST
> ```

### 可以忽略的 warning

| Warning | 原因 |
| :--- | :--- |
| `CSTR-011` | ICC2 不支援 `set_max_fanout`，會跳過這行 |
| `TLUP-035` | RC 檔太大，不會複製進 library，之後從原本的路徑讀 |
| `Redefining clock 'clk'` | 兩個 scenario 各讀一次同一份 SDC |

整個 01 的腳本在 `src/04_APR/script/01_design_setup.tcl`。
