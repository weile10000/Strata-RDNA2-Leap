from pathlib import Path
b=Path('F:/strata-r5-lp-build')
s=(b/'r511a_generate.cpp').read_text('utf8')
def sub(k,v):
 global s
 assert s.count(k)==1,k
 s=s.replace(k,v)
k='            static const bool trace_nopick = std::getenv("STRATA_SPEC_TRACE_NOPICK") != nullptr;'
sub(k,'''            static int diag_seq = -1;
            ++diag_seq;
            const char* modes = std::getenv("STRATA_R512_MODES");
            const char diag_mode = modes && diag_seq < (int)std::strlen(modes) ? modes[diag_seq] : '0';
            const bool trace_nopick = diag_mode == 'N' || diag_mode == 'D';
            if (df2_trace) std::fprintf(df2_trace,"Q %d %c\\n",diag_seq,diag_mode);''')
k='                // STOP arrived while this window ran: drop it whole (serve_skip_stopped_window).  Not committed, not printed - the server throws'
sub(k,'''                if (df2_trace && (diag_mode == 'L' || diag_mode == 'D')) {
                    std::vector<float> row(ver.vocab());
                    for (int t=0;t<T;++t) {
                        if (!ver.copy_logits(t,row.data())) return 1;
                        int u=0,v=1;
                        if(row[v]>row[u])std::swap(u,v);
                        for(int j=2;j<(int)row.size();++j) {
                            if(row[j]>row[u]){v=u;u=j;}
                            else if(row[j]>row[v])v=j;
                        }
                        std::fprintf(df2_trace,"Z %lld %d %d %d %d %.9g %.9g\\n",(long long)p,T,t,u,v,row[u],row[v]);
                    }
                }
'''+k)
sub('                    tr_k = 0;\n                }\n                if (spec_cost','                    tr_k = 0;\n                    std::fflush(df2_trace);\n                }\n                if (spec_cost')
(b/'r512t_generate.cpp').write_bytes(s.encode())
t=(b/'r512a.ninja').read_text().replace('r511a_generate','r512t_generate').replace('r512a.exe','r512t.exe')
(b/'r512t.ninja').write_text(t)
