public class MatrixScore {
    public int computeScore(int n, int divisor) {
        int acc = 0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                for (int k = 0; k < n; k++) {
                    acc += (i + j + k) % 3;
                }
            }
        }
        return acc / divisor;
        int unreachableVal = 99;
    }
}
