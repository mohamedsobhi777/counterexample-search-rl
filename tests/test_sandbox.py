import pytest
from cexsearch.sandbox import Sandbox, tokens_equal


def test_token_checker():
    assert tokens_equal('1  2\n','1\n2')
    assert not tokens_equal('1.0','1')  # Float tolerance requires a separate checker.

@pytest.mark.docker
def test_real_execution_failure_modes():
    with Sandbox() as s:
        assert s.compile('#include <iostream>\nint main(){int x;std::cin>>x;std::cout<<x+1;}').status=='compiled'
        assert s.run('4\n').stdout=='5'
        assert s.compile('this is not c++').status=='compile_error'
        with pytest.raises(RuntimeError): s.run('')
        assert s.compile('int main(){while(true){}}').status=='compiled'
        assert s.run('',timeout=.1).status=='timeout'

@pytest.mark.docker
def test_no_network_or_host_home():
    source=r'''
#include <iostream>
#include <fstream>
#include <sys/socket.h>
#include <arpa/inet.h>
int main(){
 std::ifstream secret("/home/mohamed/.netrc");
 int fd=socket(AF_INET,SOCK_STREAM,0);
 sockaddr_in a{};a.sin_family=AF_INET;a.sin_port=htons(443);inet_pton(AF_INET,"1.1.1.1",&a.sin_addr);
 std::cout << bool(secret) << " " << (connect(fd,(sockaddr*)&a,sizeof(a))==0);
}
'''
    with Sandbox() as s:
        assert s.compile(source).status=='compiled'
        assert s.run('').stdout=='0 0'

@pytest.mark.docker
def test_batch_isolation_and_arguments():
    source=r'''
#include <iostream>
#include <fstream>
int main(int argc,char**argv){
 std::ifstream old("state");std::cout<<bool(old)<<":"<<argv[1]<<":";
 int n;std::cin>>n;std::cout<<n+1;std::ofstream f("state");f<<"hello";
}
'''
    with Sandbox() as s:
        assert s.compile(source).status=='compiled'
        results=s.run_many(['1','7'],args=[['first'],['second']])
        assert [r.stdout for r in results]==['0:first:2','0:second:8']

@pytest.mark.docker
def test_header_and_output_limit():
    with Sandbox(headers={'constant.h':'#define VALUE 42\n'}) as s:
        assert s.compile('#include "constant.h"\n#include <iostream>\nint main(){std::cout<<VALUE;}').status=='compiled'
        assert s.run('').stdout=='42'
        assert s.compile('#include <iostream>\nint main(){while(true)std::cout<<"xxxxxxxxxx";}').status=='compiled'
        assert s.run('',output_limit=1024).status=='output_limit'

@pytest.mark.docker
def test_checker_files_and_paths():
    with Sandbox() as s:
        assert s.compile('#include <fstream>\n#include <iostream>\nint main(int argc,char**argv){std::ifstream f(argv[1]);int n;f>>n;std::cout<<n;}').status=='compiled'
        r=s.run_many([''],args=[['input.txt']],files=[{'input.txt':'7'}])
        assert r[0].stdout=='7'
        with pytest.raises(ValueError):s.run_many([''],files=[{'../escape':'bad'}])
