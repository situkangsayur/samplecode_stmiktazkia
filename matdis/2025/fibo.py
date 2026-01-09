

# ini hanya comments
'''
suatu hari saya pergi ke toko di hari minggu
naik delman istimewa

'''
angka_sebelumnya_lagi = 0
angka_sebelumnya = 1
tempat_penyimpanan_sementara = 0
n = 30

bintang = ""
for i in range(n):
    # print('ini adalah isi dari variable i  = '+ str(i))
    for j in range(0, i):
        bintang = bintang + "*"

    print(bintang)
    bintang = ""

    # tempat_penyimpanan_sementara = angka_sebelumnya + angka_sebelumnya_lagi
    # angka_sebelumnya_lagi = angka_sebelumnya
    # angka_sebelumnya = tempat_penyimpanan_sementara

print(tempat_penyimpanan_sementara)


