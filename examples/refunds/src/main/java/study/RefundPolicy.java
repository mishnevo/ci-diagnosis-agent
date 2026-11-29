package study;

public final class RefundPolicy {
    public int refundable(int amount) {
        if (amount < 0) {
            return 0;
        }
        return Math.min(amount, 100);
    }
}
