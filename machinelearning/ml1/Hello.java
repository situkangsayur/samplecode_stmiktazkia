import java.util.ArrayList;
import java.util.Date;
import java.util.List;


public class Hello {

  public static void main(String argsp[]){


    int[] dataNilai = {0,1,2,3,4,5,6};
    int[] matdisk = new int[10];

    List<Integer> dataNilai2 = new ArrayList<>();
    dataNilai2.add(10);
  dataNilai2.add('hello');


    Mahasiswa mhs = new Mahasiswa();
    mhs.name = "Tono";

    System.out.println("hello world!!!");
    System.out.println(mhs.name);

  }
}


class Mahasiswa {
  int id;
  String name;
  Date dateOfBirth;
  String address;
  String phoneNumber;

  public Mahasiswa(){

  }
}
