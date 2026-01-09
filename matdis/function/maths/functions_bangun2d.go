package maths

import (
	"fmt"
	"strconv"
)

func LuasPersegiPanjang(panjang int, lebar int) int {

	var hasil int
	hasil = panjang * lebar

	return hasil
}

func LuasKotak(sisi int) {
	var hasil int
	hasil = sisi * sisi
	fmt.Println("hasilnya " + strconv.Itoa(hasil))
}

func TotalHimpunan(himpunan []int) int {

	var total = 0

	for i := 0; i < len(himpunan); i++ {
		fmt.Println(" i = " + strconv.Itoa(i))
		total = total + himpunan[i]
		// fmt.Println("total = " + strconv.Itoa(total))
	}
	return total
}
