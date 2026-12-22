/*
 * NT521, APPT Small, lượt Kaggle 17/12/2026.
 * Chạy bằng JDK 17+ với lệnh java APPT12Cases.java
 *
 * Các phép thử cô lập hành vi của 12 đoạn mã. Lớp giả lập, biến và đầu
 * vào do nhóm đặt để kiểm tra giả thuyết, không phải bộ test dự án gốc.
 * PASS nghĩa là tái hiện được hành vi mô tả, không xác nhận nhãn bản vá.
 * Nguồn của các đoạn mã:
 * https://github.com/lelinhchip/NT521/blob/8b4c6d485376939091afbf95ae9239642906aa32/experiments/finetune_fix/results/kaggle_20261217_074726_791595/full/comparison/error_cases.csv
 */
import java.util.Arrays;
import java.util.Locale;

public class APPT12Cases {
    static int passed;

    static void verify(boolean ok) {
        if (!ok) throw new AssertionError("Unexpected local behavior");
    }

    static void done(int id, String message) {
        ++passed;
        System.out.printf(Locale.ROOT, "small-%05d  PASS  %s%n", id, message);
    }

    // 1. Giả lập việc đọc bản sao thất bại, giữ nguyên tham chiếu đầu vào.
    static int[] cloneAttempt(int[] original, boolean failed, boolean patched) {
        try {
            if (failed) throw new ClassNotFoundException("simulated");
            return original.clone();
        } catch (ClassNotFoundException ex) {
            if (patched) return original;
            throw new IllegalStateException("stand-in for SerializationException", ex);
        }
    }

    static void case1009() {
        int[] a = {7};
        boolean threw = false;
        try { cloneAttempt(a, true, false); }
        catch (IllegalStateException ex) { threw = ex.getCause() instanceof ClassNotFoundException; }
        int[] copy = cloneAttempt(a, false, true);
        int[] result = cloneAttempt(a, true, true);
        result[0] = 9;
        verify(threw && result == a && a[0] == 9 && copy != a && copy[0] == 7);
        done(1009, "throw -> same reference; original 7 -> 9, real copy still 7");
    }

    // 2. Dùng bộ đếm để đo riêng số lần gọi process sau khi khởi tạo.
    static class Callback {
        int calls;
        void process() { ++calls; }
    }

    static int processCalls(boolean patched) {
        Callback cb = new Callback();
        if (!patched) cb.process();
        return cb.calls;
    }

    static void case985() {
        int before = processCalls(false), after = processCalls(true);
        verify(before == 1 && after == 0);
        done(985, "explicit callback.process calls " + before + " -> " + after);
    }

    // 3. true chỉ biểu thị đi vào nhánh return null ở vị trí đang xét.
    static boolean nullBranch(String s, boolean patched) {
        if (patched) return true;
        return s.length() > 3 && (s.charAt(0) == '-' || s.charAt(0) == '+')
            && s.charAt(1) == '0' && (s.charAt(2) == 'x' || s.charAt(2) == 'X');
    }

    static void case750() {
        verify(!nullBranch("42", false) && nullBranch("42", true));
        verify(nullBranch("-0xF", false) && nullBranch("-0xF", true));
        done(750, "return-null branch: 42 false -> true; -0xF true -> true");
    }

    // 4. Chỉ xét nhánh chữ Y khi chuỗi đã đủ ba ký tự.
    static boolean yBranch(String s, boolean patched) {
        char ch = s.charAt(0);
        if (patched ? s != null : ch == 'Y') {
            return (s.charAt(1) == 'E' || s.charAt(1) == 'e')
                && (s.charAt(2) == 'S' || s.charAt(2) == 's');
        }
        return false;
    }

    static void case1078() {
        verify(!yBranch("Xes", false) && yBranch("Xes", true));
        verify(yBranch("Yes", false) && yBranch("Yes", true));
        verify(!yBranch("Xno", true));
        done(1078, "Y branch: Xes false -> true; Yes true -> true");
    }

    // 5. Đối chiếu toàn bộ bảng chân trị với biến thể small-00468.
    static void case906() {
        int before = 0, after = 0, reference = 0, mismatches = 0;
        for (boolean a : new boolean[]{false, true}) {
            for (boolean b : new boolean[]{false, true}) {
                boolean old = a && b, patch = a || b, control468 = a;
                if (old) ++before;
                if (patch) ++after;
                if (control468) ++reference;
                if (patch != control468) { ++mismatches; verify(!a && b); }
            }
        }
        verify(before == 1 && after == 3 && reference == 2 && mismatches == 1);
        done(906, "true rows out of 4: AND=1, OR=3, A=2; OR differs from A at (false,true)");
    }

    // 6. Tên phân cấp và tên đơn.
    static void case888() {
        String token = "JSC_DUPLICATE_NAMESPACE_ERROR";
        String ns = "a.b";
        int before = ns.indexOf('.'), after = ns.indexOf(token);
        verify(before == 1 && after == -1);
        verify("abc".indexOf('.') == -1 && "abc".indexOf(token) == -1);
        done(888, "a.b index " + before + " -> " + after + "; abc -1 -> -1");
    }

    // 7. Xét kết quả nguyên c do hàm so sánh trả về, không giả lập epsilon.
    static void case403() {
        for (int c : new int[]{-1, 0, 1}) {
            boolean patch = c >= 0 && !(c == 0.0);
            verify(patch == (c > 0));
        }
        int same = 0;
        double zero = 0.0, rhs = 6.0;
        boolean before = same >= 0, after = same >= 0 && !(same == 0.0);
        verify(before && !after && Double.isInfinite(rhs / zero));
        done(403, "c=0: eligible true -> false; 6.0 / 0.0 = " + rhs / zero);
    }

    // 8. Giả thiết dim có kiểu int. Chỉ đo thừa số chứa 2*pi.
    static void case376() {
        int dim = 3;
        double a = Math.pow(2 * Math.PI, -dim / 2);
        double b = Math.pow(2 * Math.PI, -dim / 2d);
        verify(-dim / 2 == -1 && -dim / 2d == -1.5);
        verify(Math.abs(a / b - Math.sqrt(2 * Math.PI)) < 1e-12);
        dim = 4;
        verify(-dim / 2 == -dim / 2d);
        done(376, String.format(Locale.ROOT, "dim=3: %.6f -> %.6f; dim=4: both exponents -2", a, b));
    }

    // 9. Xác minh thứ tự và vị trí null trong mảng kết quả.
    static Class<?>[] classes(Object[] a, boolean patched) {
        Class<?>[] out = new Class<?>[a.length];
        for (int i = 0; i < a.length; ++i) {
            out[i] = patched && a[i] == null ? null : a[i].getClass();
        }
        return out;
    }

    static void case532() {
        Object[] a = {"A", null, 2};
        boolean npe = false;
        try { classes(a, false); } catch (NullPointerException ex) { npe = true; }
        Class<?>[] after = classes(a, true);
        verify(npe && Arrays.equals(after, new Class<?>[]{String.class, null, Integer.class}));
        verify(Arrays.equals(classes(new Object[]{2}, false), classes(new Object[]{2}, true)));
        done(532, "NullPointerException -> " + Arrays.toString(after));
    }

    // 10. Chỉ xét nhánh khi evaluateStep trả về true.
    record Step(double size, boolean loop, double tmp) {}
    static Step event(double start, double time, boolean patched) {
        double dt = time - start;
        double[] y = {7.0}, tmp = {-1.0};
        double size = 0.25;
        boolean loop = true;
        if (patched) {
            if (Math.abs(dt) <= Math.ulp(start)) {
                System.arraycopy(y, 0, tmp, 0, y.length);
                size = 0;
                loop = false;
            } else { size = dt; }
        }
        return new Step(size, loop, tmp[0]);
    }

    static void case526() {
        double t = 1.0, u = Math.ulp(t);
        Step a = event(t, t + u, false), b = event(t, t + u, true);
        verify(a.equals(new Step(0.25, true, -1)));
        verify(b.equals(new Step(0, false, 7)));
        verify(event(t, t + 2*u, true).equals(new Step(2*u, true, -1)));
        done(526, "1 ULP: " + a + " -> " + b + "; 2 ULP: size=2 ULP, loop=true");
    }

    // 11. Đo cập nhật x0 và số lần yêu cầu tính f0, không chạy cả bộ giải.
    record State(double x0, int calls) {}
    static State regula(double x, boolean patched) {
        double x0 = 1, x1 = 3, rtol = 0.01, atol = 0.001;
        int calls = 0;
        if (!patched && x == x1) {
            x0 = 0.5 * (x0 + x1 - Math.max(rtol * Math.abs(x1), atol));
            ++calls;
        }
        return new State(x0, calls);
    }

    static void case9() {
        State a = regula(3, false), b = regula(3, true);
        verify(Math.abs(a.x0() - 1.985) < 1e-12 && a.calls() == 1);
        verify(b.equals(new State(1, 0)) && regula(2, false).equals(regula(2, true)));
        done(9, "x=x1: " + a + " -> " + b);
    }

    // 12. Phản ví dụ số học int. Không dùng kết quả để sửa nhãn APPT.
    static void case235() {
        int u = 65536, v = 65536;
        boolean before = u == 0 || v == 0, after = u * v == 0;
        long product = (long) u * v;
        int earlyReturn = Math.abs(u) + Math.abs(v);
        verify(!before && after && product == 4294967296L && earlyReturn == 131072);
        verify(java.math.BigInteger.valueOf(u).gcd(java.math.BigInteger.valueOf(v)).intValueExact() == 65536);
        done(235, "int product=" + (u*v) + ", long product=" + product
                + "; early return=" + earlyReturn + ", gcd=65536");
    }

    public static void main(String[] args) {
        case1009(); case985(); case750(); case1078(); case906(); case888();
        case403(); case376(); case532(); case526(); case9(); case235();
        verify(passed == 12);
        System.out.println("PASS 12/12 local checks (not full-project tests)");
    }
}
