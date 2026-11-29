import java.math.BigDecimal;
import java.math.RoundingMode;

class Refund {
    static BigDecimal settle(BigDecimal amount) {
        return amount.setScale(2, RoundingMode.HALF_UP);
    }

    public static void main(String[] amounts) {
        for (String value : amounts) {
            System.out.println(settle(new BigDecimal(value)).toPlainString());
        }
    }
}
