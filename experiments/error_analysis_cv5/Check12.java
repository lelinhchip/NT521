import java.util.*;
import java.util.function.Supplier;

// Independent, reduced branch tests. Does not compile or run upstream projects.
public class Check12 {
    static int checks;
    static String result(Supplier<?> action) {
        try {return String.valueOf(action.get());}
        catch (RuntimeException ex) {return ex.getClass().getSimpleName();}
    }
    static void verify(String id, String input, Supplier<?> oldFn, Supplier<?> newFn, String a, String b) {
        String oldValue=result(oldFn), newValue=result(newFn);
        if (!oldValue.equals(a) || !newValue.equals(b))
            throw new AssertionError(id+": "+oldValue+" -> "+newValue);
        System.out.println("small-"+id+" | "+input+" | "+oldValue+" -> "+newValue+" | PASS");
        checks++;
    }
    static int excerpt(String str,int p,int mode) {
        // excerpt.equals(LINE) assumed true
        boolean ok=switch(mode) {
            case 0 -> p>=0 && p<str.length();
            case 1 -> str!=null;
            default -> p>=0 && p<=str.length();
        };
        if(!ok) return -1; // sentinel for skipped loop
        for(int i=0;i<p;i++) str.charAt(i);
        return p;
    }
    static String gcdBranch(int u,int v,boolean patch) {
        if((patch? Math.abs(u)==1:Math.abs(u)<=1)||Math.abs(v)<=1) return "1";
        return "continue";
    }
    static boolean equal(double x,double y,boolean patch) {
        return (patch?x==0.0:Double.isNaN(x)&&Double.isNaN(y))||x==y;
    }
    record Data(int getRowCount){}
    static String dataBranch(Data d,boolean patch) {
        if(patch?d!=null:d==null) return "return";
        return "rows="+d.getRowCount();
    }
    static int step(String s,int p,boolean patch) {
        return p+Character.charCount(Character.codePointAt(s,patch?0:p));
    }
    static double next(double x0,double x1,double rtol,double atol,boolean patch) {
        return 0.5*((patch?(int)x0:x0)+x1-Math.max(rtol*Math.abs(x1),atol));
    }
    static int increase(String[] a,String[] b,boolean patch) {
        int n=0;
        for(int i=0;i<a.length;i++) {
            if(patch && (a[i]==null || b[i]==null)) continue;
            int d=b[i].length()-a[i].length();
            if(d>0) n+=3*d;
        }
        return n;
    }
    public static void main(String[] args) {
        String s="abc",npe="NullPointerException";
        verify("00732","abc,4",()->excerpt(s,4,0),()->excerpt(s,4,1),"-1","StringIndexOutOfBoundsException");
        verify("00453","abc,3",()->excerpt(s,3,0),()->excerpt(s,3,2),"-1","3");
        verify("00453","abc,4",()->excerpt(s,4,0),()->excerpt(s,4,2),"-1","-1");
        verify("00705","6,0",()->gcdBranch(6,0,false),()->gcdBranch(6,0,true),"1","1");
        verify("00705","0,6",()->gcdBranch(0,6,false),()->gcdBranch(0,6,true),"1","continue");
        for(int start:new int[]{5,3}) {
            int end=3;
            verify("00007",start+",3",()->end<0,()->end<0||end<start,"false",start==5?"true":"false");
        }
        verify("00647","0,7",()->equal(0,7,false),()->equal(0,7,true),"false","true");
        verify("00647","7,0",()->equal(7,0,false),()->equal(7,0,true),"false","false");
        verify("00647","NaN,NaN",()->equal(Double.NaN,Double.NaN,false),()->equal(Double.NaN,Double.NaN,true),"true","false");
        verify("00146","null",()->dataBranch(null,false),()->dataBranch(null,true),"return",npe);
        verify("00146","2 rows",()->dataBranch(new Data(2),false),()->dataBranch(new Data(2),true),"rows=2","return");
        String ns="org.demo";
        verify("00900",ns,()->ns.indexOf('.'),()->ns.indexOf(0,'.'),"3","-1");
        boolean needs=true,closure=true;
        for(boolean skip:new boolean[]{true,false})
            verify("00110","skip="+skip,()->needs&&closure,()->needs&&!skip&&closure,"true",String.valueOf(!skip));
        String mixed="A\uD83D\uDE00B";
        verify("00930","A+U+1F600+B,pos=1",()->step(mixed,1,false),()->step(mixed,1,true),"3","2");
        verify("00930","ABCD,pos=1",()->step("ABCD",1,false),()->step("ABCD",1,true),"2","2");
        for(int lower:new int[]{5,2})
            verify("00446","abc,"+lower,()->lower,()->lower>s.length()?s.length():lower,""+lower,lower==5?"3":"2");
        verify("01092","0.8,1.2,0,0.1",()->next(.8,1.2,0,.1,false),()->next(.8,1.2,0,.1,true),"0.95","0.5499999999999999");
        String[] a={null,"a"}, b={"x","abc"};
        verify("00533","null in search",()->increase(a,b,false),()->increase(a,b,true),npe,"6");
        verify("00533","null in replacement",()->increase(b,a,false),()->increase(b,a,true),npe,"0");
        System.out.println(checks+" local checks passed for 12 samples.");
    }
}
