package main

import (
	"fmt"
	"strconv"
)

func luasPersegiPanjang(panjang int, lebar int) int {

	var hasil int
	hasil = panjang * lebar

	return hasil
}

func luasKotak(sisi int) {
	var hasil int
	hasil = sisi * sisi
	fmt.Println("hasilnya " + strconv.Itoa(hasil))
}

func totalHimpunan(himpunan []int) int {

	var total = 0

	for i := 0; i < len(himpunan); i++ {
		fmt.Println(" i = " + strconv.Itoa(i))
		total = total + himpunan[i]
		// fmt.Println("total = " + strconv.Itoa(total))
	}
	return total
}
