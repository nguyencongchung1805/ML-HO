# Báo Cáo Dữ Liệu Động Học Phản Ứng Gốc Hydroxyl (•OH) Mở Rộng
**Đề tài:** Ứng dụng học máy trong dự đoán động học phản ứng phân hủy các chất độc hại hữu cơ với gốc hydroxyl  
**Cập nhật ngày:** 26/10/2026  
**File dữ liệu chính:** `crawled_kOH_dataset.xlsx` (Thư mục `Nghiên cứu khoa học`)

---

## 1. Tóm Tắt Tổng Quan Dataset

| Chỉ số | Mục tiêu Đề cương | Kết quả Thực tế Đạt được | Đánh giá |
| :--- | :---: | :---: | :---: |
| **Số hợp chất hữu cơ duy nhất (Unique Canonical Compounds)** | $> 2,000$ | **2,023** | ✅ Vượt cam kết |
| **Tổng số bản ghi đo động học (Kinetic Records)** | — | **3,975** | ✅ Dữ liệu đa dạng theo $T$ & $\text{pH}$ |
| **Số bài báo / Nguồn trích xuất (Papers & Databases)** | $\ge 5$ | **8 nguồn chính** | ✅ Toàn diện |
| **Biến mục tiêu 1: Hằng số tốc độ $\log k_{\text{OH}}$** | Có | **Khoảng: $6.000$ – $12.128$** (Trung bình: $9.495$) | ✅ Phân bố chuẩn hóa |
| **Biến mục tiêu 2: Năng lượng hoạt hóa Gibbs $\Delta G^\ddagger$ (kcal/mol)** | Tính theo Eyring | **Khoảng: $0.908$ – $9.268$** (Trung bình: $4.500$) | ✅ Đạt chuẩn nhiệt động học |
| **Dải nhiệt độ ($T$)** | Đa nhiệt độ | **$3^\circ\text{C}$ – $85^\circ\text{C}$** | ✅ Phù hợp mô hình đa điều kiện |
| **Dải $\text{pH}$** | Đa môi trường | **$0.0$ – $13.0$** | ✅ Phù hợp môi trường AOPs |

---

## 2. Nguồn Gốc Dữ Liệu & Phân Bố Đóng Góp

Dữ liệu được hợp nhất và chuẩn hóa qua 3 trụ cột dữ liệu chính:

1. **Zhong et al. (2021) - Chemical Engineering Journal (CEJ)**:
   - File gốc: `mmc1.xlsx` (1,159 hợp chất; gồm 1,089 hợp chất sạch + 70 ngoại lai).
   - Điều kiện: Pha lỏng nước, $25^\circ\text{C}$.
   - Vai trò: Tập nền tảng chuẩn mực cho mô hình QSAR gốc hydroxyl.

2. **Liu et al. (2025) - Environmental Science & Technology (ES&T)**:
   - File gốc: `es4c11950_si_002.xlsx` (2,357 bản ghi động học, 1,794 hợp chất duy nhất).
   - Điểm vượt trội: Bổ sung đa nhiệt độ ($3\text{–}85^\circ\text{C}$), $\text{pH}$ thực nghiệm ($0\text{–}13$), và hằng số phân ly axit $\text{p}K_a$.

3. **Google NotebookLM - Trích xuất từ các bài báo tổng quan kinh điển (PDFs)**:
   - Tổng cộng: **459 bản ghi** được crawl trực tiếp qua NotebookLM session.
   - Phân loại:
     - **168 hợp chất hoàn toàn mới** (New Compounds) chưa hề có trong Zhong hay Liu, giúp quy mô vượt mốc 2,000 hợp chất.
     - **291 bản ghi đối chứng** (Cross-validation) kiểm chứng chéo độ tin cậy giữa các phòng thí nghiệm.
   - Các nguồn trích xuất chính:
     - **Buxton et al. (1988) - JPCRD**: "Critical Review of rate constants for reactions of hydrated electrons, hydrogen atoms and hydroxyl radicals" (DOI: `10.1063/1.555805`).
     - **Wols & Hofman-Caris (2012) - Water Research**: "Review of photochemical reaction constants of organic micropollutants" (DOI: `10.1016/j.watres.2012.03.036`).
     - **Wojnárovits & Takács (2014) - Radiation Physics and Chemistry**: "Rate constants of hydroxyl radical reactions with pesticides and other water pollutants" (DOI: `10.1016/j.radphyschem.2013.09.003`).
     - **Herrmann et al. (2010) - ChemPhysChem**: "Aqueous-phase free-radical chemistry" (DOI: `10.1002/cphc.201000533`).
     - **Ma et al. (2021) - Water Research**: "Kinetics of advanced oxidation processes" (DOI: `10.1016/j.watres.2020.116746`).
     - **Gozzi et al. (2015) - Chemosphere**: Dược phẩm, thuốc trừ sâu và chất chuyển hóa (DOI: `10.1016/j.chemosphere.2015.01.033`).
     - **Shemer & Elovitz et al. (2006) - Chemosphere**: Hợp chất hữu cơ trong xử lý nước (DOI: `10.1016/j.chemosphere.2005.08.058`).

---

## 3. Các Nhóm Hóa Chất Mới Bổ Sung Từ NotebookLM

1. **Amin thơm & Dẫn xuất Anilin (12 chất):** Aniline, o/m/p-Toluidine, 2/3/4-Chloroaniline, 2/3/4-Nitroaniline, N-Methylaniline, N,N-Dimethylaniline, Diphenylamine.
2. **Phenol & Polyhydroxybenzen (12 chất):** Catechol, Resorcinol, Hydroquinone, Guaiacol, Syringol, o/m/p-Cresol, 2/3-Nitrophenol, 2,4-Dinitrophenol.
3. **Hợp chất Lưu huỳnh hữu cơ (15 chất):** Cysteine, Methionine, Thiophene, Ethanethiol, Dimethyl sulfide (DMS), DMSO, Glutathione, Thiazole, 2-Mercaptoethanol, Thiophenol, Thioglycolic acid, DTT, Thiodiglycol, Sulfolane.
4. **Nucleobase & Dị vòng Nitơ (18 chất):** Uracil, Thymine, Cytosine, Adenine, Guanine, Pyrazine, Pyrimidine, Purine, Benzotriazole, Benzothiazole, Acridine, Carbazole, Pyrazole, Indole, Benzimidazole, Piperidine, Morpholine, Piperazine.
5. **Chất hóa dẻo, Phthalates & Chất bảo quản (10 chất):** DMP, DEP, DBP, Bisphenol A (BPA), BHA, BHT, Methylparaben, Ethylparaben, Propylparaben.
6. **Dược phẩm, Thuốc giảm đau & Tim mạch (28 chất):** Ibuprofen, Naproxen, Diclofenac, Ketoprofen, Paracetamol, Atenolol, Metoprolol, Propranolol, Carbamazepine, Sulfamethoxazole, Trimethoprim, Ciprofloxacin, Sulfadiazine, Sulfamethazine, Sulfathiazole, Fluoxetine, Sertraline, Venlafaxine, Citalopram, Tramadol, Ranitidine, Metformin, Salicylic acid, Pindolol, Timolol, Bisoprolol, Carvedilol, Diltiazem, Verapamil, Amlodipine.
7. **Kháng sinh Beta-lactam & Cephalosporin (3 chất):** Ampicillin, Amoxicillin, Cephalexin.
8. **Thuốc trừ sâu, s-Triazine & Phenylurea (16 chất):** Simazine, Propazine, Cyanazine, Prometryn, Ametryn, Terbutryn, Linuron, Diuron, Monuron, Chlorotoluron, Isoproturon, Fenuron, Permethrin, Cypermethrin, Deltamethrin, Imidacloprid, Acetamiprid, Bentazone.
9. **Hydrocacbon thơm đa vòng (PAHs) & VOCs Halogen hóa (20 chất):** Naphthalene, Anthracene, Phenanthrene, Fluorene, Pyrene, Fluoranthene, Chrysene, Acenaphthene, Dichloromethane, Chloroform, TCE, PCE, 1,2-Dichloroethane, Bromoform, 1,2/1,4-Dichlorobenzene, Trichlorobenzenes, Hexachlorobenzene, Biphenyl, PCB.
10. **Axit amin, Đường & Polyols (25 chất):** Aspartate, Glutamate, Histidine, Proline, Serine, Threonine, Asparagine, Glutamine, Arginine, Lysine, Creatine, D-Glucose, D-Fructose, D-Galactose, D-Ribose, Sucrose, Maltose, Lactose, Cellobiose, Raffinose, Xylose, Inositol, Sorbitol, Pentaerythritol, Triethylene glycol.

---

## 4. Công Thức Chuyển Đổi & Chuẩn Hóa Nhiệt Động Học

### Phương trình Eyring tính Năng lượng Hoạt hóa Gibbs ($\Delta G^\ddagger$):
$$\Delta G^\ddagger = R T \ln\left( \frac{k_B T}{h \cdot k_{\text{OH}}} \right)$$

Trong đó:
- $R = 1.9872 \times 10^{-3}\ \text{kcal/(mol}\cdot\text{K)}$: Hằng số khí lý tưởng.
- $k_B = 1.380649 \times 10^{-23}\ \text{J/K}$: Hằng số Boltzmann.
- $h = 6.62607015 \times 10^{-34}\ \text{J}\cdot\text{s}$: Hằng số Planck.
- $T$: Nhiệt độ phản ứng tính theo Kelvin ($T(\text{K}) = T(^\circ\text{C}) + 273.15$).
- $k_{\text{OH}}$: Hằng số tốc độ bậc hai thực nghiệm ($\text{M}^{-1}\text{s}^{-1} = \text{L}\cdot\text{mol}^{-1}\text{s}^{-1}$).
- Đơn vị đầu ra: **$\text{kcal/mol}$**.

### Chuẩn hóa Cấu trúc Phân tử (SMILES Canonicalization):
- Sử dụng **RDKit (`Chem.MolToSmiles(mol, canonical=True)`)** để chuẩn hóa tất cả các biểu diễn chuỗi phân tử về dạng duy nhất.
- Khử trùng lặp (deduplication) hoàn toàn dựa trên cấu trúc hình học chuẩn hóa.
- Tự động tính toán Khối lượng phân tử (MW) và mã InChIKey định danh quốc tế.

---

## 5. Cấu Trúc Các Sheet Trong `crawled_kOH_dataset.xlsx`

1. **`Unique_Compounds` (2,023 dòng):** Danh mục hợp chất độc lập duy nhất dùng cho huấn luyện mô hình học máy (Canonical SMILES, InChIKey, Primary Name, MW, Chemical Class, Mean $\log k_{\text{OH}}$, Std $\log k_{\text{OH}}$, Mean $\Delta G^\ddagger$, Min/Max pH, Min/Max Temp, Nguồn gốc).
2. **`All_Kinetic_Records` (3,975 dòng):** Tất cả các phép đo động học thực nghiệm cụ thể kèm đầy đủ điều kiện nhiệt độ $T$, $\text{pH}$, dung môi/pha, năng lượng hoạt hóa Arrhenius $E_a$, và DOI bài báo.
3. **`Zhong2021_mmc1_1159` (1,159 dòng):** Dữ liệu chuẩn gốc từ Zhong et al. (2021).
4. **`Liu2025_EST_2357` (2,357 dòng):** Dữ liệu chuẩn đa điều kiện từ Liu et al. (2025).
5. **`NotebookLM_PDF_Papers` (459 dòng):** Toàn bộ dữ liệu trích xuất từ các tài liệu PDF trong NotebookLM (Buxton, Wols, Wojnarovits, Herrmann, Gozzi...).
