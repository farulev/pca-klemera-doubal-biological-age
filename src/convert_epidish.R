load('F:/HUMAN LONGEVITY COMPLETED/data/refs/centDHSbloodDMC.m.rda')
cat('Loaded centDHSbloodDMC.m:', dim(centDHSbloodDMC.m), '\n')
cat('Cols:', paste(colnames(centDHSbloodDMC.m), collapse=','), '\n')
write.csv(centDHSbloodDMC.m, 'F:/HUMAN LONGEVITY COMPLETED/data/refs/centDHSbloodDMC.csv', row.names=TRUE)
