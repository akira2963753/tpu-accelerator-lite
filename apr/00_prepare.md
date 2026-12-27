# 進入 APR 前的準備
## 整體流程
整個 APR 從合成的 netlist 和 SDC 開始，在 ICC2 做完 01 ~ 06，再補 dummy metal、重看時序，最後才是 sign-off。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figs/apr_flow_dark.svg">
  <img src="figs/apr_flow.svg" alt="APR Flow">
</picture>

### 每個步驟需要的檔案
編號就是 `src/04_APR/script/` 裡腳本的編號，`tcl/` 是 `script/tcl/`。製程檔案的完整路徑在 VII。

| Step | 需要的檔案 | 產出 | 時間 |
| :--- | :--- | :--- | :---: |
| SYN Synthesis | RTL, `syn16.tcl`, StdCell / IO / SRAM 的 `.db` | `CHIP_syn.v`, `CHIP_syn.sdc` | |
| 00 Prepare | `CHIP_syn.v`, `CHIP_syn.sdc`, 製程的 `.db`, `.lef`, `.tf` | `CHIP.v`, `mcmm/CHIP.sdc`, `NDM/` | |
| 01 Design Setup | `NDM/`, `.tf`, `CHIP.v`, `CHIP.upf`, `.nxtgrd` (worst, best), `mcmm/` | `design_setup` | 01 + 02 約 30 分鐘 |
| 02 Design Planning | `CHIP.io`, `tcl/` 的 `create_corner_pad`, `create_power_pad`, `macro_app_options`, `place_macros`, `macro_place.txt`, `create_boundary_cells`, `create_tap_cells`, `pns`, `pg_fix` | `die_init`, `before_pns`, `design_planning` | |
| 03 Placement | `tcl/` 的 `add_tie` | `place_opt`, `placement` | 約 2 小時 |
| 04 CTS | `tcl/` 的 `cts_setup`, `cts_app_options`, `m2_rail`, `pg_fix`, `pg_bump` | `cts`, `cts_m2`, `cts_pg` | 約 2 小時 |
| 05 Route | Antenna rule `.tcl`, `tcl/` 的 `route_app_options`, `bump_signal`, `bump_power_pad`, `eco` | `rt_auto`, `ropt1` ~ `ropt8`, `route` | 約 3 小時，手動 ECO 另外約 2 小時 |
| 06 DFM | `tcl/` 的 `create_fillers`, `signoff_fix`, `add_io_text_adfp` (只在 server 上) | `dfm` | 約 30 分鐘 |
| 07 Stream Out | GDS layer map, StdCell / IO / SRAM / BondPad 的 GDS | `CHIP.gds` | 約 4 分鐘 |
| 10 Dummy Fill | `CHIP.gds`, FEOL / BEOL dummy 規則檔, `fix_feol.py`, `merge_fill.py` | `CHIP_F1.gds`, `icv/b1/BEOL.gds` | 約 20 分鐘 |
| STA Timing with Fill | `icv/b1/BEOL.gds`, `tcl/` 的 `read_fill` | setup, hold 都要 0 違反 | |
| 08 Write Outputs | 時序乾淨的 block | `CHIP_pr.v`, `CHIP_pr_lvs.v`, `CHIP_pr.sdf` | |
| DRC, Antenna | `CHIP_F1.gds`, DRC 和 Antenna 規則檔 (`10_fill_drc.sh`) | `icv/d1`, `icv/a1` | 約 20 分鐘 |
| LVS | `CHIP_F1.gds`, `CHIP_pr_lvs.v`, 各 IP 的 SPICE, LVS 規則檔 (`09_lvs.sh`) | `icv/lvs3`, `icv/lvs4` | |
| Post-sim | `CHIP_pr.v`, `CHIP_pr.sdf`, 各 IP 的 Verilog model, testbench (`05_POST/`) | 模擬 log | |

時間是這個設計 (32x32 TPU，約 45 萬個 instance、160 顆 SRAM) 跑一次的結果，空白的是沒有記錄。

> [!NOTE]
> **為什麼補完 dummy 還要再看一次時序？**
>
> dummy metal 會增加線的寄生電容，讓路徑變慢。這次原本 setup 0 違反，補完 dummy 變成 -30 ps、152 條違反，所以**一定要把 dummy 讀回 ICC2 重算**。有違反就手動 ECO，再從 06 補 filler 重跑下來。

> [!NOTE]
> **06 之後還有一個小步驟**
>
> 輸出 GDS 之前，用 `script/tcl/signoff_fix.tcl` 的 `check_signoff` 先檢查 via 包覆。這次找到 86 個，修到 0 才往下走。

---
## I. Prepare ndm
在先進製程中，IC Compiler II 不在吃 db 檔，而是改成 ndm 檔，因此我們必須要把所有的 db 檔都轉成 ndm 檔，包括 stdcell、stdio 以及 sram。

一個 ndm 裡面同時有 timing 和 physical 的資料，所以轉換時要準備三種檔案 :

| 檔案 | 提供什麼 |
| :--- | :--- |
| `.db` | Timing 和 power，每個 PVT corner 一個檔 |
| `.lef` | Cell 的外框、pin 的位置、不能繞線的區域 |
| `.tf` | Technology file，定義金屬層和 site |

轉換用的工具是 **Library Manager (`lm_shell`)**，不是在 `icc2_shell` 裡面做。我們一共跑三支腳本，得到四個 ndm :

| 資料夾 | 腳本 | 讀入的 `.lef` | 產生的 ndm |
| :--- | :--- | :--- | :--- |
| `db2ndm` | `create_ndm_stdcell.tcl` | StdCell | `N16ADFP_StdCell.ndm` |
| `db2ndm` | `create_ndm_stdio.tcl` | StdIO, BondPad | `N16ADFP_StdIO.ndm`, `ADFP_stdIO_physical_only.ndm` |
| `sram2ndm` | `sram_db2ndm.tcl` | SRAM | `sram.ndm` |

三支腳本都讀 5 個 corner 的 `.db` : ss 0.72V、ff 0.88V 各有 125°C 和 -40°C，再加上 tt 0.8V 25°C。

> [!NOTE]
> **為什麼 stdio 會產生兩個 ndm ?**
>
> Bond pad (bump) 只有 `.lef`，沒有 `.db`，因為它只是一塊金屬，沒有 timing。Library Manager 會把這種只有 physical 的 cell 另外放進 `ADFP_stdIO_physical_only.ndm`。**02 放 bump 會用到，`create_lib` 時不能漏掉。**

### SRAM 的轉換
SRAM 最單純，一個 workspace 就對應一個 ndm，流程就是建立 workspace、讀檔、檢查、輸出 :
```tcl
create_workspace -flow normal -technology $TECH_FILE SRAM_WORKSPACE

read_db $DB_FILES
read_lef $LEF_FILE

check_workspace
commit_workspace -output "./sram.ndm"
report_lib ./sram.ndm
```
這支腳本用的是相對路徑，所以要先把 `.tf`、`.lef` 和 5 個 `.db` 複製到 `sram2ndm` 裡面。

### StdCell 與 StdIO 的轉換
這兩支腳本幾乎一樣，只差在讀入的檔案。它們用的是 `exploration` flow，讓工具自己分組，再一次產生所有的 ndm :
```tcl
create_workspace -scale_factor 10000 -flow exploration \
    -technology N16ADFP_APR_ICC2_11M.10a_addPW.tf ADFP_stdIO

# 設定每一層的 routing_direction、track_offset 以及 site (跟 01 的設定一樣)

read_db { ... }
read_lef -convert_sites {{core unit}} -cell_boundary by_cell_size { ... }

group_libs
process_workspaces -check_options "-allow_missing"
sh mv *.ndm icc2_cell_lib
```
- `-convert_sites {{core unit}}` : `.lef` 裡的 site 叫 `core`，technology file 裡叫 `unit`，要換成同一個名字，cell 才擺得上 row。
- `group_libs` : 把同一組 cell 的不同 corner 合成一個 ndm，名字取 `.db` 檔名共同的開頭，所以會叫做 `N16ADFP_StdCell`。
- `-allow_missing` : `.db` 和 `.lef` 的 cell 沒有完全對上時，還是繼續做。

這裡用的 `.tf` 是 `db2ndm` 裡的 `_addPW` 版本，跟 01 `create_lib` 用的不是同一個檔案。

### 執行與檢查
```tcl
# 先在 terminal 進到 db2ndm，打 lm_shell 開啟工具
source create_ndm_stdcell.tcl
```
腳本最後一行是 `exit`，跑完會自動離開，所以 stdio 要重新開一次 `lm_shell` 再 `source create_ndm_stdio.tcl`。StdIO 那次只花了 17 秒。

跑完看 `lm_output.txt`，要有這兩行，而且沒有 `Error`。以 StdIO 為例，兩個 ndm 都成功就是 `2/2` :
```
Workspace check succeeded!
Information: 2/2 workspaces processed successfully (LMUI-044)
```

`lm_output.txt` 每次執行都會重寫，所以 stdcell 跑完要先看過，再跑 stdio。

最後把 `icc2_cell_lib` 裡的三個和 `sram2ndm` 的 `sram.ndm` 複製到 APR 資料夾的 `NDM/`。ndm 是資料夾，要用 `cp -r`。只要製程檔案沒有換，**這一步只需要做一次**，之後的 APR 都可以直接用。

---
## II. IO Pad
對我們合成完的 design 進行 IO Pad 的包裝，而在 ADFP 中，我們只會有下面兩種 IO Pad (1) PDCDG_V (2) PDCDG_H，基本上來說，只要我們看到 V 就代表了這個 pin 要放在上下，而 H 則是放在左右兩側，整個流程中都是固定這樣的邏輯。
- I : core 送到 output pad 的資料
- IE : Input Enable 
- OEN : Output Enable (active low)
- PAD : chip 外部的 pin
- C : Input pad 送進 core 的資料
```verilog
// Input Pad
PDCDG_H ipad (
	.I(1'b0),
	.IE(1'b1),
	.OEN(1'b1),
	.PAD(data_i),
	.C(ioc_data_i)
);

// Output Pad
PDCDG_H opad (
	.I(ioc_data_o),
	.IE(1'b0),
	.OEN(1'b0),
	.PAD(data_o),
	.C()
);
```

然後這裡有兩種做法，第一種是我們把 IO Pad 包裝好後跟著 design 一起拿去合成，第二種方法則是在 design 合成後的 netlist 上，直接包上 IO Pad。

---
## III. Prepare the netlist and sdc file 
準備好合成後的 verilog 檔案，並加入上述提到的 IO Pad 包裝即可。至於 sdc 的話我們需要進去把一些只適用於 design compiler 階段的 constraint 註解掉，像是以下這些指令都需要註解掉
- `set_operating_conditions`
- `set_wire_load_model`
- `set_dont_touch_network`
- `set_ideal_network`
- `set_fix_hold`

這次實際用到的 SDC 只有兩種要拿掉，用 `sed` 直接產生 APR 要用的版本 :

| 指令 | 為什麼要拿掉 |
| :--- | :--- |
| `set_operating_conditions` | APR 的電壓和溫度由每個 corner 設定。SDC 比 corner 檔晚載入，**會把溫度蓋掉而且不會報錯** |
| `set_ideal_network` (clk) | 合成時沒有 clock tree，才把 clk 當理想。APR 要做真的 clock tree，留著會影響 CTS |

```bash
sed -e 9,12d -e /ideal_net/d ../02_SYN/Netlist/CHIP_syn.sdc > mcmm/CHIP.sdc
```

`9,12d` 是我們這份 SDC 裡 `set_operating_conditions` 的行號，**換專案要先打開檔案確認**。

> [!WARNING]
> **netlist 和 SDC 要來自同一次合成**
>
> 重新合成後兩個檔案要一起換，只換一個的話 port 或 cell 名稱可能對不上。

### 要保留的 constraint
| Constraint | 這次的值 |
| :--- | :---: |
| `create_clock` | 1 ns |
| `set_input_delay` / `set_output_delay` | 0.4 ns |
| `set_input_transition` | data 0.2 ns，clk 0.1 ns |
| `set_load` | 1 pF (晶片外面的負載) |
| `group_path` | `IN`, `OUT` 分開看 |

> [!NOTE]
> **包了 pad 之後**
>
> 輸入的外面是板子或另一顆晶片，所以用 `set_input_transition`，不要再用 core 的 cell 當 `set_driving_cell`。輸出的 `set_load` 也不能用晶片內部那種很小的電容。

### 隨階段改變的 uncertainty
| Stage | Setup uncertainty | Clock |
| :---: | :---: | :---: |
| 合成 | 0.2 ns，多留給繞線 | ideal |
| 寫出 SDC | 0.1 ns | ideal |
| Placement | 0.14 ns，留給 crosstalk | ideal |
| CTS 之後 | 0.1 ns | 真實的 clock tree |

越前面不知道的東西越多，所以留越多。CTS 之後 skew 已經算進去，就要調小。

---
## IV. Multi-Corner Multi Mode
晶片在不同的電壓、溫度和製程條件下速度不一樣，所以 ICC2 要同時看好幾種條件 :
- **Mode** : 晶片的工作模式，例如正常運作或測試模式，我們只有一種 `Mfunc`
- **Corner** : 一組電壓、溫度、RC 條件，我們有最慢的 `max` 和最快的 `min`
- **Scenario** : 一個 mode 加一個 corner，時序就是一個 scenario 一個 scenario 去看

| | `Mfunc:max` | `Mfunc:min` |
| :--- | :---: | :---: |
| 看什麼 | **Setup** | **Hold** |
| Core 電壓 | 0.72 V | 0.88 V |
| IO 電壓 | 1.62 V | 1.98 V |
| 溫度 | 125 °C | -40 °C |
| RC | `rcworst` | `rcbest` |
| Derate | early 0.95 | late 1.05 |

setup 怕太慢，所以用最慢的條件檢查；hold 怕太快，所以用最快的條件檢查。Derate 則是再把其中一邊算得悲觀一點，留給晶片上每個地方的差異。

### 要準備的檔案
| 檔案 | 內容 |
| :--- | :--- |
| `mcmm/CHIP.mcmm.tcl` | 建立 mode, corner, scenario，再依序讀入下面三個檔 |
| `mcmm/CHIP.corner_max.tcl` | `max` 的電壓、溫度、RC、derate |
| `mcmm/CHIP.corner_min.tcl` | `min` 的電壓、溫度、RC、derate |
| `mcmm/CHIP.sdc` | 上一節清理過的 SDC，兩個 scenario 讀同一份 |

以 `CHIP.corner_max.tcl` 為例 :
```tcl
set_parasitic_parameters -early_spec rcworst -late_spec rcworst
set_temperature 125
set_process_number 1
set_voltage 0.72 -object_list VDD
set_timing_derate -early 0.95 -cell_delay -net_delay
```

IO 電壓不在 corner 檔裡，是 02 的 `pns.tcl` 才設定的。

---
## V. 準備 IO Constraint
IO Constraint 包含了整個外部的 IO Pad、Core Power Pad 以及 IO Power Pad 的擺放位置，Core Power Pad 是 chip 內部 core 的供電 pad (0.8V)，而 IO Power Pad 則是 chip 外部 IO Pad 或是 ESD 的供電 Pad (1.8V)，因此在這一步我們除了要決定擺放的位置，還要決定 Core Power Pad 以及 IO Power Pad 共需要幾組才夠。

### Core Power Pad 要幾組 ? 
由於 Core Power Pad 是供給內部 core 的，所以當然要按照 design 的 power 來做決定，相對容易的流程是我們可以透過 Design Compiler 搭配 saif 檔的方式，得到較為準確的功耗值，當然我們可以在向上推估個 1 ~ 1.5 倍的餘裕空間。接著在 Pad 的文件裡，能找到 VDD/VSS Pad 所能承受的電流或是功率，用這樣去算所需的 VDD/VSS 對數，而在 ADFP 中與成熟製程不同的是一組 power 就代表一組 VDD / VSS 了。

### IO Power Pad 要幾組 ?
根據 https://yodalee.me/2025/05/aprmaterial/ 給的建議 IO Pad Core Power Pad 以及 IO Power Pad 應要各三分之一，當然它有提到這是相對穩定的方法，確保信號不會有問題。

而決定好後，可以先撰寫 `create_power_pad.tcl` 如下所示 : 
```tcl
create_cell {core_power1 core_power2 core_power5 core_power6} N16ADFP_StdIO/PVDD1CDGM_H
create_cell {core_power3 core_power4 core_power7 core_power8} N16ADFP_StdIO/PVDD1CDGM_V
create_cell {io_power1 io_power3} N16ADFP_StdIO/PVDD2CDGM_H
create_cell {io_power2 io_power4} N16ADFP_StdIO/PVDD2CDGM_V
```

> [!NOTE]
> 上面是一開始規劃的 8 組。TPU 最後用 **6 組 core power pad** (上面 3 組、下面 3 組，都是 `_V`) 加 4 組 IO power pad，core 主要靠 bump 直接供電。最新版在 `src/04_APR/CHIP.io` 和 `create_power_pad.tcl`。

### 如何擺放與撰寫 CHIP.io
決定好 Pad 的數目後，接下來我們就可以來撰寫擺放的位置，通常我們會希望 Power Pad 的擺放要平均且交錯，避免出現離電源太遠而缺乏供電的問題，並且四個邊要盡量平均，然後在 clock 的兩邊盡量放上 VDD VSS 夾住，避免有其他訊號跑進來干擾 clock，並且 clock 擺放的位置也要盡量在最短的路徑上，這樣 CTS 才會好做 (可以未來再回來調整)，`CHIP.io` 的撰寫如下所示。

```Tcl
ioring.left
{{order_only}
core_power1
ipad_clk
ipad_rst_n
io_power1
ipad_host_type_0
ipad_host_type_1
ipad_host_valid
core_power2
ipad_host_out_ready
ipad_host_data_i_0
}
;

ioring.top
{{order_only}
core_power3
ipad_host_data_i_1
ipad_host_data_i_2
io_power2
ipad_host_data_i_3
ipad_host_data_i_4
core_power4
ipad_host_data_i_5
ipad_host_data_i_6
ipad_host_data_i_7
}
;

ioring.right
{{order_only}
core_power5
opad_host_data_o_0
opad_host_data_o_1
io_power3
opad_host_data_o_2
core_power6
opad_host_data_o_3
opad_host_data_o_4
opad_host_data_o_5
}
;

ioring.bottom
{{order_only}
core_power7
opad_host_data_o_6
opad_host_data_o_7
io_power4
opad_host_ready
opad_host_out_valid
core_power8
opad_busy
opad_done
}
;
```

---
## VI. 工作資料夾
在 server 的 `Desktop/tpu/` 底下，新開一個 APR 資料夾，跑 01 之前要有這些東西 :

| 檔案 / 資料夾 | 內容 | 從哪裡來 |
| :--- | :--- | :--- |
| `CHIP.v` | 合成後的 netlist，約 50 MB | `02_SYN/Netlist/CHIP_syn.v` |
| `CHIP.upf` | VDD, VSS, VDDPST 三個電源 | 自己寫 |
| `CHIP.io` | 每個 pad 放在哪一邊、順序 | 自己寫，見 V |
| `mcmm/CHIP.sdc` | 清理過的 SDC | `02_SYN/Netlist/CHIP_syn.sdc`，見 III |
| `mcmm/CHIP.mcmm.tcl` | 建立 mode, corner, scenario | 自己寫，見 IV |
| `mcmm/CHIP.corner_max.tcl`, `CHIP.corner_min.tcl` | 每個 corner 的 PVT, RC, derate | 自己寫，見 IV |
| `NDM/` | 4 個 reference library | 見 I |
| `script/`, `script/tcl/` | 01 ~ 10 的腳本 | repo 的 `src/04_APR/script` |

> [!WARNING]
> **兩個 CHIP.v 不要搞混**
>
> `01_RTL/CHIP.v` 只有 7 KB，是 RTL 的頂層。APR 要用的是合成後那份 50 MB 的 `CHIP_syn.v`，名字剛好一樣。

---
## VII. Server 檔案路徑
所有製程相關的檔案都在這個資料夾底下，以下的表格用 `$COL` 代替 :
```tcl
set COL /usr/cad/ADFP/Executable_Package/Collaterals
```

### Technology (`$COL/Tech`)

| 用途 | 路徑 (`$COL/Tech/...`) | 哪一步用 |
| :--- | :--- | :---: |
| Technology file | `APR/N16ADFP_APR_ICC2/N16ADFP_APR_ICC2_11M.10a.tf` | 01 |
| RC (worst) | `RC/N16ADFP_STARRC/N16ADFP_STARRC_worst.nxtgrd` | 01 |
| RC (best) | `RC/N16ADFP_STARRC/N16ADFP_STARRC_best.nxtgrd` | 01 |
| Antenna rule | `APR/N16ADFP_APR_ICC2/N16ADFP_APR_ICC2_11M_Antenna.10a.tcl` | 05 |
| GDS layer map | `APR/N16ADFP_APR_ICC2/N16ADFP_APR_ICC2_Gdsout_11M.10a.map` | 07 |
| Dummy (FEOL) | `DUMMY/N16ADFP_Dummy_ICV/FEOL/Dummy_FEOL_ICV_16nm_ADFP_FFP.10a.encrypt` | 10 |
| Dummy (BEOL) | `DUMMY/N16ADFP_Dummy_ICV/BEOL/Dummy_BEOL_ICV_16nm_ADFP_FFP.10a.encrypt` | 10 |
| DRC | `DRC/N16ADFP_DRC_ICV/LOGIC_TopMr_DRC/N16ADFP_DRC_ICV_11M.11_1a.encrypt` | 10 |
| Antenna DRC | `DRC/N16ADFP_DRC_ICV/ANTENNA_DRC/N16ADFP_DRC_ICV_11M_ANT.11_1a.encrypt` | 10 |
| LVS | `LVS/N16ADFP_LVS_ICV/MAIN_DECK/N16ADFP_LVS_ICV` | 09 |
| LVS 附屬檔 | `LVS/N16ADFP_LVS_ICV/` 的 `source.added`, `unit.cdl`, `MAIN_DECK/DFM/` | 09 |

### IP (`$COL/IP`)

| IP | 用途 | 路徑 (`$COL/IP/...`) | 哪一步用 |
| :---: | :--- | :--- | :---: |
| StdCell | Timing (.db, CCS) | `stdcell/N16ADFP_StdCell/CCS/` | 合成, 轉 ndm |
| | Verilog model | `stdcell/N16ADFP_StdCell/VERILOG/N16ADFP_StdCell.v` | Gate-sim, Post-sim |
| | LEF | `stdcell/N16ADFP_StdCell/LEF/lef/N16ADFP_StdCell.lef` | 轉 ndm |
| | GDS | `stdcell/N16ADFP_StdCell/GDS/N16ADFP_StdCell.gds` | 07 |
| | SPICE | `stdcell/N16ADFP_StdCell/SPICE/` | 09 |
| IO pad | Timing (.db, NLDM) | `stdio/N16ADFP_StdIO/NLDM/` | 合成, 轉 ndm |
| | Verilog model | `stdio/N16ADFP_StdIO/VERILOG/N16ADFP_StdIO.v` | Gate-sim, Post-sim |
| | LEF | `stdio/N16ADFP_StdIO/LEF/N16ADFP_StdIO.lef` | 轉 ndm |
| | GDS | `stdio/N16ADFP_StdIO/GDS/N16ADFP_StdIO.gds` | 07 |
| | SPICE | `stdio/N16ADFP_StdIO/SPICE/` | 09 |
| SRAM | Timing (.db, NLDM) | `sram/N16ADFP_SRAM/NLDM/` | 合成, 轉 ndm |
| | Verilog model | `sram/N16ADFP_SRAM/VERILOG/N16ADFP_SRAM_100a.v` | Gate-sim, Post-sim |
| | LEF | `sram/N16ADFP_SRAM/LEF/N16ADFP_SRAM_100a.lef` | 轉 ndm |
| | GDS | `sram/N16ADFP_SRAM/GDS/N16ADFP_SRAM_100a.gds` | 07 |
| | SPICE | `sram/N16ADFP_SRAM/SPICE/` | 09 |
| Bond pad | LEF (bump 用的 cell) | `bondpad/N16ADFP_BondPad/LEF/N16ADFP_BondPad.lef` | 轉 ndm |
| | GDS | `bondpad/N16ADFP_BondPad/GDS/N16ADFP_BondPad.gds` | 07 |

DesignWare 的模擬檔不在 `$COL`，在 `/usr/cad/synopsys/synthesis/cur/dw/sim_ver/`。

### NDM (APR 資料夾的 `NDM/`)

| 檔案 | 內容 |
| :--- | :--- |
| `N16ADFP_StdCell.ndm` | Standard cell |
| `N16ADFP_StdIO.ndm` | IO pad, power pad |
| `ADFP_stdIO_physical_only.ndm` | Bond pad (bump)，只有 physical |
| `sram.ndm` | SRAM |

這四個怎麼產生的，見 I。

### Project (`~/Desktop/tpu`)

| 資料夾 | 內容 |
| :--- | :--- |
| `00_TESTBED` | `PATTERN.sv`, `TESTBED.sv`, `makefile` |
| `01_RTL` | RTL，在這裡跑 `01_run` |
| `02_SYN` | 合成，`Netlist/` 有 `CHIP_syn.v`, `CHIP_syn.sdc`, `CHIP_syn.sdf`，`Report/` 是報告 |
| `03_GATE` | Gate-sim，跑 `03_run` |
| `04_APRv2` | **最新的 APR**，library `CHIP`，最後的 block 是 `fill3`，GDS 是 `CHIP_F3.gds` |
| `04_APR` | 舊版 (`CHIP_R4`)，bump 間距沒過 DRC，留著對照 |
| `05_POST` | Post-sim，跑 `05_run` |
| `db2ndm` | 轉 StdCell 和 StdIO 的 ndm，結果在 `icc2_cell_lib/` |
| `sram2ndm` | 轉 SRAM 的 ndm |

> [!WARNING]
> **ICV 要在 tcsh 裡跑**
>
> `icv` 的路徑只設在 tcsh，在 bash 會出現 `icv: command not found`。先打 `tcsh` 再跑 `10_fill_drc.sh` 和 `09_lvs.sh`。
