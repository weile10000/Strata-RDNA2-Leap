from pathlib import Path
b=Path('F:/strata-r5-lp-build')
s=(b/'r511_generate.cpp').read_text('utf8')
a='            auto windows_ok ='
s=s.replace(a,'''            static int index511 = -1;
            ++index511;
            const char* modes511 = std::getenv("R511_TEST");
            const char mode511 = modes511 && index511 < (int)std::strlen(modes511) ? modes511[index511] : '0';
            req_short_read = mode511 == 'X' ? 0 : 64;
'''+a)
i=s.index('                    static const int precision =')
j=s.index('                    // --lookup-max-t',i)
s=s[:i]+'''                    const int precision = mode511 == 'B' ? 1 : mode511 == 'C' ? 2 : 0;
                    if (mode511 >= '1' && mode511 <= '8') T = std::min(T, mode511 - '0');
                    if (mode511 >= 'a' && mode511 <= 'h') T = std::min(T, mode511 - 'a' + 1);
'''+s[j:]
s=s.replace("precision == 1 ||","precision == 1 || (mode511 >= 'a' && mode511 <= 'h') ||")
(b/'r511w_generate.cpp').write_bytes(s.encode())
t=(b/'r511.ninja').read_text('utf8').replace('r511_generate','r511w_generate').replace('r511.exe','r511w.exe')
(b/'r511w.ninja').write_text(t)
