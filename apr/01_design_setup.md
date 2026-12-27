# 建立 Library
## I. 建立 Lib 與設定
這一步我們會使用指令來進行建立，原因是 IC Compiler II 的 GUI 中 ndm 沒辦法選取資料夾 (ndm是資料夾形式)，他只能夠選取檔案。
```tcl
create_lib CHIP -ref_libs 
	{NDM/ADFP_stdIO_physical_only.ndm \ 
	 NDM/N16ADFP_StdCell.ndm \
	 NDM/N16ADFP_StdIO.ndm \ 
	 NDM/sram.ndm} \
    -technology /usr/cad/ADFP/Executable_Package/Collaterals/Tech/APR/N16ADFP_APR_ICC2/N16ADFP_APR_ICC2_11M.10a.tf
```

當我們建立完 library 之後，每當我們讀入一個新的 Verilog 檔案，或是我們想要做存檔的時候，就會多新增一個 block 出來，讓我們能夠做版本控制。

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
read_verilog ./CHIP_syn.v -top CHIP
link_block # 這個指令會自動執行，不打也無所謂
```

---
## III. 讀入 Table Look-Up Plus (TLU+)
Table Look-Up Plus 檔案裡面包含了每一層 Metal 以及 Via 的詳細 RC 參數，讓 EDA Tool 能夠通過查表快速計算出導線的 RC 延遲。
```tcl
read_parasitic_tech -tlup /usr/cad/ADFP/Executable_Package/Collaterals/Tech/RC/N16ADFP_STARRC/N16ADFP_STARRC_worst.nxtgrd -name max

read_parasitic_tech -tlup /usr/cad/ADFP/Executable_Package/Collaterals/Tech/RC/N16ADFP_STARRC/N16ADFP_STARRC_best.nxtgrd -name min

report_lib -parasitic_tech [current_lib]

set_parasitic_parameters -early_spec min
set_parasitic_parameters -late_spec max
```

