package main

import (
	"fmt"
	"strconv"

	"tazkia.ac.id/function/maths"
)

// golang

func main() {

	var x int
	x = 10

	var y float32

	x = 10

	y = float32(x * 10)

	fmt.Println(y)
	fmt.Println("------------------")

	var hasil int
	hasil = maths.LuasPersegiPanjang(10, 12)

	fmt.Println(hasil)
	fmt.Println("------------------")

	maths.LuasKotak(100)

	fmt.Println("------------------")

	// membuat variable himpurnan dan diisi dengan anggotanya
	var himpunan [6]int
	// isi himpunan dengan anggota himpunan
	himpunan = [6]int{0, 1, 2, 3, 4, 5}

	fmt.Println(himpunan)
	var totalHimpunan int = maths.TotalHimpunan(himpunan[:])

	fmt.Println("jadi totalnya adalah : " + strconv.Itoa(totalHimpunan))

}
