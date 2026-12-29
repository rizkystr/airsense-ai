# AirSense AI

Prediksi PM2.5 satu jam ke depan dengan Random Forest dan Feedforward Neural Network.

## Menjalankan

    pip install pdm
    pdm install
    pdm run train
    pdm run app

Aplikasi terbuka di http://localhost:8501.

Jika unduhan otomatis gagal, unduh ZIP dari
https://archive.ics.uci.edu/dataset/501 dan simpan sebagai `data/beijing.zip`.

## Metode

- Data: 12 stasiun, per jam, Maret 2013 sampai Februari 2017.
- Fitur: polutan dan cuaca saat ini, jam dan bulan (sin/cos), arah angin, stasiun.
- Nilai kosong: forward fill maksimal 3 jam, sisanya median data latih. Target tidak diisi.
- Pembagian data: berdasarkan waktu (uji mulai 1 Maret 2016) agar tidak bocor.
- FNN: lapisan 128-64-32, ReLU, Adam, early stopping (MLPRegressor scikit-learn).
- Evaluasi: MAE, RMSE, R², dibandingkan dengan baseline nilai terakhir.
