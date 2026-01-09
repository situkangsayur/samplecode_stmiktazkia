#include <stdio.h>

// 
int f(int x){
	return 2*x-1;
}

long factorial(int x){
	long temp = 1;

	for(int i = 1; i <= x; i++){
		temp = temp * i;	
	}
	return temp;
}

// void factorial_with_void(int x){
// 	printf(x);
// }



int main() {
    printf("%ld \n",factorial(10));
		
    return 0; // Indicates successful execution
}
