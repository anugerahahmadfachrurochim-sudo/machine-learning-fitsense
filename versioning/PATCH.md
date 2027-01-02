# PATCH — Perbaikan Bug

Bagian **PATCH** adalah angka ketiga pada `MAJOR.MINOR.PATCH`.
Naikkan PATCH jika hanya memperbaiki bug atau melakukan perbaikan internal tanpa menambah fitur dan tanpa mengubah kontrak API/prediksi.

```text
MAJOR.MINOR.PATCH
              ▲
              └── angka ini
```

## Nilai saat ini

| Item | Nilai |
|---|---|
| PATCH | **0** |
| Contoh versi | `1.0.0` |
| Jika naik | `1.0.0` → `1.0.1` |

## Kapan PATCH harus naik

1. Memperbaiki validasi input observasi yang salah menerima nilai tidak valid.
2. Memperbaiki error 500 saat payload kosong atau field hilang.
3. Memperbaiki bug perhitungan data quality / feature engineering.
4. Memperbaiki bug yang membuat model crash atau mengembalikan NaN.
5. Update dependensi keamanan (patch) tanpa mengubah perilaku prediksi.

## Yang wajib dilakukan saat PATCH naik

- [ ] Naikkan angka PATCH: `X.Y.Z`.
- [ ] Jalankan `pwsh versioning/bump.ps1 -Part patch -Message "..."` agar branch rilis `X.Y.Z` dan tag `vX.Y.Z` dibuat dan diverifikasi.
