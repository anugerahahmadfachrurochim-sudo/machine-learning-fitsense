# VERSION — FitSense ML Service

Panduan lengkap versioning untuk **machine-learning-fitsense** (layanan ML/AI FitSense).

Aplikasi ini memakai **Semantic Versioning 2.0.0 (SemVer)** dengan format:

```text
MAJOR.MINOR.PATCH
  │     │     └── perbaikan bug / patch (tanpa mengubah kontrak API/prediksi)
  │     └──────── fitur atau model baru yang kompatibel ke belakang
  └────────────── perubahan besar / breaking change
```

## Versi saat ini

| Item | Nilai |
|---|---|
| Versi | **1.0.0** |
| Branch | `1.0.0` |
| Tag Git | `v1.0.0` |
| Sumber versi di kode | file `VERSION` (isi: `1.0.0`) |

## Arti setiap angka

### 1. MAJOR — perubahan besar / breaking change

Naikkan **MAJOR** (dan reset MINOR & PATCH ke `0`) jika perubahan membuat backend
atau klien lama tidak kompatibel lagi dengan layanan ML.

Contoh untuk ML FitSense:

- Menghapus atau mengganti nama endpoint (misalnya `/predict` → `/v2/predict`).
- Mengubah bentuk payload request/response yang dikonsumsi backend.
- Menghapus atau mengganti field hasil prediksi yang sudah dipakai backend/mobile.
- Mengubah arti label/kelas output (misalnya kategori aktivitas atau organ-system
  screening) sehingga hasil lama tidak sebanding dengan hasil baru.
- Mengganti skema data latih/model yang mewajibkan backend mengirim format observasi baru.

Efek: `1.4.2 → 2.0.0`

### 2. MINOR — fitur baru yang kompatibel

Naikkan **MINOR** (dan reset PATCH ke `0`) jika menambah kemampuan baru tanpa
merusak pemanggil yang sudah ada.

Contoh untuk ML FitSense:

- Menambah endpoint baru, misalnya prediksi risiko atau ringkasan tren.
- Menambah field opsional pada response prediksi.
- Menambah dukungan jenis aktivitas/olahraga, metrik tubuh, atau sinyal baru yang
  bersifat opsional.
- Meningkatkan model (retraining dengan data baru) selama format input/output
  dan arti label tidak berubah.
- Menambah parameter opsional (misalnya `locale` atau `modelVersion`) dengan default aman.

Efek: `1.4.2 → 1.5.0`

### 3. PATCH — perbaikan bug

Naikkan **PATCH** jika hanya memperbaiki bug atau melakukan perbaikan internal
tanpa menambah fitur dan tanpa mengubah kontrak API/prediksi.

Contoh untuk ML FitSense:

- Memperbaiki validasi input observasi yang salah menerima nilai tidak valid.
- Memperbaiki error 500 saat payload kosong atau field hilang.
- Memperbaiki bug perhitungan data quality / feature engineering.
- Memperbaiki bug yang membuat model crash atau mengembalikan NaN.
- Memperbaiki dokumentasi/typo pesan error atau performa loading model tanpa mengubah output.
- Update dependensi keamanan (patch) tanpa mengubah perilaku prediksi.

Efek: `1.4.2 → 1.4.3`

## Aturan penting

1. Format selalu `MAJOR.MINOR.PATCH` dengan angka bulat non-negatif, tanpa awalan `v`
   di dalam file versi (`v1.0.0` hanya dipakai untuk tag Git).
2. Satu rilis hanya menaikkan **satu** angka:
   - Breaking → MAJOR naik, MINOR dan PATCH jadi `0`.
   - Fitur/model baru kompatibel → MINOR naik, PATCH jadi `0`.
   - Bug fix → PATCH naik.
3. **1.0.0** adalah rilis stabil pertama; setelah rilis, isi versi yang sudah
   dipublikasikan tidak boleh diubah — buat versi baru.
4. Sebelum 1.0.0 (`0.y.z`) layanan masih tahap awal; API dan model boleh berubah
   kapan saja. PATCH untuk perbaikan, MINOR untuk fitur.
5. Pre-release ditulis dengan tanda hubung: `1.0.0-alpha.1`, `1.0.0-beta.1`,
   `1.0.0-rc.1`. Build metadata dengan tanda plus: `1.0.0+dataset.2026-12`.
6. Retraining model yang mengubah perilaku prediksi secara signifikan tetapi tidak
   mengubah kontrak API tetap minimal **MINOR**, dan `modelVersion` di response
   sebaiknya diperbarui agar bisa dilacak.
7. Urutan versi: `1.0.0-alpha.1 < 1.0.0-beta.1 < 1.0.0-rc.1 < 1.0.0 < 1.0.1 < 1.1.0 < 2.0.0`.

## Cara menentukan kenaikan versi

Tanyakan berurutan:

1. Apakah backend/klien lama **rusak** oleh perubahan ini (endpoint, payload, arti label)? → **MAJOR**
2. Apakah ada **kemampuan/model/endpoint baru** yang kompatibel? → **MINOR**
3. Apakah hanya **memperbaiki yang salah** tanpa fitur baru? → **PATCH**

Jika ragu antara dua pilihan, pilih yang lebih tinggi dampaknya bagi pemanggil layanan.

## Contoh riwayat versi

| Versi | Jenis | Perubahan |
|---|---|---|
| 1.0.0 | MAJOR awal | Rilis stabil pertama layanan ML FitSense |
| 1.0.1 | PATCH | Perbaiki validasi observasi tidak valid |
| 1.0.2 | PATCH | Perbaiki error saat payload kosong |
| 1.1.0 | MINOR | Tambah endpoint ringkasan tren |
| 1.1.1 | PATCH | Perbaiki bug feature engineering heartbeat |
| 1.2.0 | MINOR | Retraining model dengan data baru (kontrak sama) |
| 2.0.0 | MAJOR | Ubah bentuk payload prediksi (breaking) |

## Rilis, branch, dan tag Git

- Branch rilis aktif: `1.0.0` (mengikuti nomor MAJOR.MINOR.PATCH rilis berjalan).
- Setiap rilis stabil diberi tag: `v<MAJOR>.<MINOR>.<PATCH>` (contoh `v1.0.0`).
- Pre-release boleh diberi tag `v1.0.0-rc.1`.
- Selalu samakan isi file `VERSION`, riwayat di dokumen ini, dan tag Git.

## Kompatibilitas antar komponen FitSense

| Komponen | Versi saat ini | Catatan kompatibilitas |
|---|---|---|
| ML service (`machine-learning-fitsense`) | 1.0.0 | Prediksi dipanggil backend |
| Backend API (`backendfitsense`) | 1.0.0 | Konsumen utama layanan ML |
| Mobile (`mobilefitsense`) | 1.0.0+1 | Menerima hasil lewat backend |

- Perubahan **MINOR** ML harus tetap kompatibel dengan backend versi 1.x.
- Perubahan **MAJOR** ML wajib dikoordinasikan dengan backend dan disertai catatan rilis.
- Perubahan internal training yang tidak mengubah kontrak atau perilaku prediksi
  tidak perlu menaikkan versi layanan.

## Checklist sebelum rilis

- [ ] Tentukan jenis perubahan (MAJOR / MINOR / PATCH).
- [ ] Jalankan `pwsh versioning/bump.ps1 -Part <major|minor|patch> -Message "..."` (otomatis memperbarui `versioning/version.json`, `VERSION`, `VERSION.md`, `versioning/*.md`, menjalankan `pytest`, membuat branch rilis `X.Y.Z`, commit, annotated tag `vX.Y.Z`, verifikasi `versioning/verify.ps1`, dan push branch + tag).
- [ ] Untuk verifikasi manual kapan saja, jalankan `pwsh versioning/verify.ps1 -Tag vX.Y.Z -CheckGit`.
