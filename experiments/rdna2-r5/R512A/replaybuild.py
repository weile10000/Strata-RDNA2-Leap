from pathlib import Path
b=Path('F:/strata-r5-lp-build')
s=(b/'r512t_generate.cpp').read_text('utf8')
def sub(a,v):
 global s
 assert s.count(a)==1
 s=s.replace(a,v)
sub("const bool trace_nopick = diag_mode == 'N' || diag_mode == 'D';",'''const bool replay = diag_mode >= 'A' && diag_mode <= 'Z';
            const bool trace_nopick = replay;
            char key512[]="STRATA_R512_PICK_A";
            key512[sizeof(key512)-2]=diag_mode;
            const char* selection = replay ? std::getenv(key512) : nullptr;''')
sub('if (o.suffix_draft <= 0 || df2_skip_min <= 0 || !req_df2) return false;', 'if (replay || o.suffix_draft <= 0 || df2_skip_min <= 0 || !req_df2) return false;')
a='                        const int k = sfx.propose(S_look - 1, sbuf.data());\n                        sfx_match = sfx.last_match();'
sub(a,a+'''
                        // Replay only the source selection and width. Never supply a token.
                        if (selection) {
                            const char* q=selection;
                            while (*q) {
                                long long pos=-1; int width=0;
                                if (std::sscanf(q,"%lld/%d",&pos,&width)!=2) return 1;
                                if (pos==p) {
                                    if (width<2 || width>S_look || width>k+1 || width>(int)sbuf.size()+1) return 1;
                                    T=width; from_sfx=true; break;
                                }
                                q=std::strchr(q,',');
                                if (!q) break;
                                ++q;
                            }
                        }''')
sub("(diag_mode == 'L' || diag_mode == 'D')","replay")
(b/'r512r_generate.cpp').write_bytes(s.encode())
t=(b/'r512t.ninja').read_text().replace('r512t_generate','r512r_generate').replace('r512t.exe','r512r.exe')
(b/'r512r.ninja').write_text(t)
