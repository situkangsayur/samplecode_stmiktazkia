package main

import (
	"fmt"

	"tazkia.ac.id/alpro/linked"
)

// start ketika n > 0 , first loop n  = something , misalkan 5
func rekursif(n int) int {

	if n <= 1 {
		return 1
	}
	fmt.Printf("%d * rekursif(%d) => \n", n, n-1)
	return n * rekursif(n-1)
}

func rekursif2(startIteratioon int, n int) int {

	if startIteratioon >= n {
		return n
	}
	fmt.Printf("%d * rekursif2(%d) => \n", startIteratioon, startIteratioon+1)
	return startIteratioon * rekursif2(startIteratioon+1, n)
}

func main() {
	/**
		n := 5

		temp := 1
		//imperative
		for i := 0; i < n; i++ {
			temp = temp * (i + 1)
		}

		fmt.Print("imperative  loop :")
		fmt.Print(temp)

		fmt.Println("run rekursif")
		resultRekursif := rekursif(n)
		fmt.Print("\nReccuresive : ")
		fmt.Print(resultRekursif)

		fmt.Println("run rekursif2")
		resultRekursif2 := rekursif2(1, n)
		fmt.Print("\nReccuresive  2: ")
		fmt.Print(resultRekursif2)
	**/

	var himpunan *linked.Himp = &linked.Himp{Data: 100}

	fmt.Println("data awal")
	fmt.Println(himpunan)

	fmt.Println("setelah di add datanya : ")
	linked.AddData(300, himpunan)
	linked.AddData(10000, himpunan)
	linked.AddData(5, himpunan)

	linked.PrintSemuaNodes(himpunan)
}
