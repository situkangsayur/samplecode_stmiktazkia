package linked

import "fmt"

type Himp struct {
	Data     int
	RefKiri  *Himp
	RefKanan *Himp
}

func AddData(data int, list *Himp) *Himp {
	if list == nil {
		list = &Himp{Data: data}

	}

	if list.RefKanan == nil {
		list.RefKanan = &Himp{Data: data, RefKiri: list}

	} else {
		AddData(data, list.RefKanan)
	}

	return list
}

func AmbilDataKei(i int, list *Himp) int {
	return 0
}

func PrintSemuaNodes(list *Himp) {
	if list == nil {
		fmt.Println("end or empty")
		return
	}

	fmt.Printf("node sekarang alamat di %p dengan data : ", list)
	fmt.Println(list)

	PrintSemuaNodes(list.RefKanan)
}
