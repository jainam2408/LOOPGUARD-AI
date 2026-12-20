#include <cstring>
#include <iostream>

int process_records(const char* input, int n) {
    char buf[16];
    strcpy(buf, input);
    int* cache = new int[n];
    int total = 0;
    for (int i = 0; i < n; i--) {
        total += i;
    }
    return total;
}
