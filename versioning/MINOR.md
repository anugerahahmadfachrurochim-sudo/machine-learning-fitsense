# MINOR — Fitur / Model Baru yang Kompatibel

Bagian **MINOR** adalah angka kedua pada `MAJOR.MINOR.PATCH`.
Naikkan MINOR jika menambah kemampuan atau model baru tanpa merusak pemanggil yang sudah ada.

```text
MAJOR.MINOR.PATCH
        ▲
        └── angka ini
```

## Nilai saat ini

| Item | Nilai |
|---|---|
| MINOR | **0** |
| Contoh versi | `1.0.0` |
| Jika naik | `1.0.0` → `1.1.0` |

## Kapan MINOR harus naik

1. Menambah endpoint baru, misalnya prediksi risiko atau ringkasan tren.
2. Menambah field opsional pada response prediksi.
3. Menambah dukungan jenis aktivitas/olahraga, metrik tubuh, atau sinyal baru yang opsional.
4. Meningkatkan model (retraining dengan data baru) selama format input/output dan arti label tidak berubah.

## Yang wajib dilakukan saat MINOR naik

- [ ] Reset PATCH ke `0`: `X.Y.0`.
- [ ] Jalankan `pwsh versioning/bump.ps1 -Part minor -Message "..."` agar branch rilis `X.Y.0` dan tag `vX.Y.0` dibuat dan diverifikasi.
