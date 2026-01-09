luas_rumah = [100, 200, 300, 400]

def harga_rumah(x):
    return x * 2 * 1000000


# entry point code
if __name__ == '__main__':

    himpunan_harga_rumah = []

    for i in range(len(luas_rumah)):
        himpunan_harga_rumah.append(harga_rumah(luas_rumah[i]))
        print('harga rumah untuk luas {} adalah {}'.format( str(luas_rumah[i]),str(harga_rumah(luas_rumah[i]))))

    print()
    print('himpunan harga rumah (kodomain) dari himpunan luas rumah (domain) {} adalah {}'.format(luas_rumah, himpunan_harga_rumah))

