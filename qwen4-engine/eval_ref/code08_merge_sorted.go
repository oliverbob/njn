// Reference solution for prompts/code.jsonl code08:
//   func MergeSorted(a, b []int) []int merging two sorted slices.
// Written 2026-12-18 to complete the quality eval: the IQ4_XS
// generation for this prompt was prose-only (no code) and the IQ3_XXS one was
// complete and correct, so this records the canonical answer next to the logs.
// UNVERIFIED ON THIS MACHINE: no Go toolchain installed (g++ present, go absent).
// Logic mirrors the IQ3_XXS generation, which was judged correct.
package main

import "fmt"

func MergeSorted(a, b []int) []int {
	result := make([]int, 0, len(a)+len(b))
	i, j := 0, 0
	for i < len(a) && j < len(b) {
		if a[i] <= b[j] {
			result = append(result, a[i])
			i++
		} else {
			result = append(result, b[j])
			j++
		}
	}
	result = append(result, a[i:]...)
	result = append(result, b[j:]...)
	return result
}

func main() {
	cases := []struct{ a, b []int }{
		{[]int{1, 3, 5}, []int{2, 4, 6}},
		{[]int{}, []int{1, 2}},
		{[]int{1, 2}, []int{}},
		{[]int{1, 1, 1}, []int{1}},
		{[]int{2, 4, 6, 8}, []int{1, 3, 5}},
	}
	for _, c := range cases {
		got := MergeSorted(c.a, c.b)
		fmt.Println(got)
	}
}